"""Label-free target inference. SOURCE and optional target-normal calibrations."""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import Source, Target, digest, gather, tasks, write
from .guided_score import (
    READS,
    evaluation_masks,
    extract_fixed,
    fit,
    quantile,
    score,
    system,
)
from .guided_train import OUT, Trial, load
from .interval_relation import setup, source
from .weak_readout import SHA


def model(arm, seed, mode, task):
    if arm == "C":
        assert mode == "Z"
        from .guided_model import GuidedRead

        frozen = source(Path("results"), seed)
        frozen.read.__class__ = GuidedRead
        return frozen, SHA[seed]
    stage = "source" if mode == "Z" else mode
    path = Trial.endpoint(arm, stage, task if mode == "U" else None) / (
        "selected.pt" if mode == "Z" else "final.pt"
    )
    ck = load(path)[0]
    return ck, digest(path)


def source_blocks():
    src = Source()
    records = src.groups["select"][1]
    assert len(records) == 1
    ends = np.array([e for i, e in src.panel("select", 1)])
    # Split whole gaps across roles. No normal selection footprints reused.
    for j in range(3):
        es = np.concatenate(
            [
                np.linspace(a + 192, b - 192, 6, dtype=int)
                for a, b in zip(ends[j::3], ends[j + 1 :: 3])
            ]
        )
        assert np.abs(ends[:, None] - es[None]).min() >= 192
        yield records[0], es


def target_blocks(t):
    x = t.normal()[0]
    for r in np.array_split(np.arange(len(x)), 3):
        assert len(r) > 256
        yield x, np.linspace(r[0] + 191, r[-1], min(512, len(r) - 191), dtype=int)


def calibration(m, blocks, path, network):
    if path.exists():
        info = torch.load(path, map_location="cuda", weights_only=False)
        assert info["network"] == network
        return info
    groups = []
    for x, ends in blocks:
        entry = []
        masks = evaluation_masks(x.shape[-1], "cuda")
        for i in range(0, len(ends), 16):
            entry.append(extract_fixed(gather(x, ends[i : i + 16]), m, masks)[0])
        groups.append(tuple(map(torch.cat, zip(*entry))))
    params = fit(tuple(torch.cat(a) for a in zip(*groups[:2])))
    s = system(score(groups[2], params)[0])
    result = dict(params=params, threshold=quantile(s), n=len(s), network=network)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{__import__('os').getpid()}.tmp")
    torch.save(result, tmp)
    tmp.replace(path)
    return result


def graph_runner(m, x, pars):
    mask = evaluation_masks(x.shape[-1], "cuda")

    def evaluate():
        data, _ = extract_fixed(x, m, mask)
        return torch.stack([system(score(data, p["params"])[0]) for p in pars], 1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            check = evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        output = evaluate()
    g.replay()
    torch.testing.assert_close(output, check, rtol=2e-5, atol=2e-5)

    def run(new):
        x.copy_(new)
        g.replay()
        return output.clone()

    # Graph arguments are borrowed device pointers. Retain mask and all other
    # input storages for the entire lifetime, not just the first replay.
    run.keepalive = evaluate
    return run


@torch.no_grad()
def execute(arm, seed, mode, names, bs=48, bench=False):
    setup(seed)
    folder = OUT / "banks" / arm / str(seed) / mode
    cached = None
    for task in names:
        if (folder / (task + ".json")).exists() and not bench:
            continue
        start = time.perf_counter()
        if mode == "U" or cached is None:
            cached = model(arm, seed, mode, task)
        m, sha = cached
        t = Target(task)
        dest = folder / (task if mode == "U" else "shared")
        pars = [calibration(m, source_blocks(), dest / "source.pt", sha)]
        if mode == "Z":
            pars.append(
                calibration(m, target_blocks(t), folder / task / "normal.pt", sha)
            )
        lo, hi = t.panels["public" if mode == "Z" else "query"]
        if mode == "Z":
            lo = min(lo, t.panels["query"][0])
            hi = max(hi, t.panels["query"][1])
        run = graph_runner(m, t.get(np.arange(lo, lo + bs)), pars)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        batches = []
        for a in range(lo, min(hi, lo + bs * 24) if bench else hi, bs):
            n = min(bs, hi - a)
            batches.append(run(t.get(np.arange(a, a + bs).clip(max=hi - 1)))[:n])
            if len(batches) == 2 or a + bs >= hi or len(batches) % 128 == 0:
                fresh = t.get(np.arange(a, a + bs).clip(max=hi - 1))
                ref = extract_fixed(
                    fresh, m, evaluation_masks(fresh.shape[-1], "cuda")
                )[0]
                expected = torch.stack(
                    [system(score(ref, p["params"])[0]) for p in pars], 1
                )
                torch.testing.assert_close(
                    batches[-1], expected[:n], rtol=2e-5, atol=2e-5
                )
            if len(batches) == 20:
                torch.cuda.synchronize()
                print(
                    task, "windows/s", 20 * bs / (time.perf_counter() - t0), flush=True
                )
        z = torch.cat(batches).cpu().numpy()
        assert np.isfinite(z).all()
        print(
            arm,
            task,
            z.shape,
            len(z) / (time.perf_counter() - t0),
            time.perf_counter() - start,
            flush=True,
        )
        if not bench:
            bank = folder / (task + ".npz")
            np.savez_compressed(bank, scores=z)
            write(
                bank.with_suffix(".json"),
                dict(
                    arm=arm,
                    seed=seed,
                    mode=mode,
                    task=task,
                    network=sha,
                    input=t.identity["numeric"],
                    start=lo,
                    end=hi,
                    panels=t.panels,
                    thresholds=[p["threshold"].tolist() for p in pars],
                    bank=digest(bank),
                    seconds=time.perf_counter() - start,
                    columns=READS,
                ),
            )
        del run, batches


if __name__ == "__main__":
    arm, seed, mode, *names = sys.argv[1:]
    execute(
        arm,
        int(seed),
        "Z" if mode == "bench" else mode,
        names or tasks(),
        bench=mode == "bench",
    )
