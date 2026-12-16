"""Score the four missing states. No target labels or replacement readout."""

import argparse
from pathlib import Path
import time
import numpy as np
import torch
from .. import correspondence_predict as fast
from .design import ROOT, MAPPING, SEEDS, Cell, info, digest


def net(c):
    from ..innovation_train import load

    meta = info(c.endpoint.with_name("done.json"))
    sha = digest(c.endpoint)
    assert meta["checkpoint"] == sha
    m, ck = load(c.endpoint)
    assert ck["step"] == 2000 and m.cell == MAPPING[c.rep] and not m.training
    assert all(t.grad is None for t in m.parameters())
    return m, sha


def publish(path, fields, **data):
    from ..data import write

    assert not path.exists()
    np.savez(path, **data)
    write(path.with_suffix(".json"), dict(**fields, sha=digest(path)))


@torch.no_grad()
def source(c, m, sha):
    from ..data import gather
    from ..guided_real import source_blocks
    from ..correspondence_data import batches

    # Same genuine normal windows as correspondence_evaluate.holdout.
    folder = c.work / "holdout"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (c.tag + ".npz")
    if path.with_suffix(".json").exists():
        return
    try:
        path.with_suffix(".claim").touch(exist_ok=False)
    except FileExistsError:
        return
    begin = time.monotonic()
    data = {}
    for d, domain in enumerate(["TEP", "HAI"]):
        scores, risks = [], []
        for clean, _, _ in batches("real", "select", d, 8):
            x = torch.as_tensor(clean, device="cuda").flatten(0, 1)
            blocks = [
                m(x, h.expand(len(x), -1, -1), loss=False)
                for h in fast.evaluation_masks(x.size(-1), "cuda")
            ]
            risks.append(
                torch.stack(
                    [
                        (v["reconstruction"].flatten(-2) - x.mT).square().mean((1, 2))
                        for v in blocks
                    ]
                ).mean(0)
            )
            scores.append(torch.stack([v["score"] for v in blocks]).mean(0))
        data[domain + "_mse"] = torch.cat(risks).cpu().numpy()
        data[domain] = torch.cat(scores).cpu().numpy()
    x, ends = list(source_blocks())[-1]
    data["normal"] = (
        torch.cat(
            [
                fast.predict(m, gather(x, ends[i : i + 16]))
                for i in range(0, len(ends), 16)
            ]
        )
        .cpu()
        .numpy()
    )
    assert data["normal"].shape == (510, 3) and all(
        np.isfinite(u).all() for u in data.values()
    )
    publish(path, dict(model=sha, seconds=time.monotonic() - begin), **data)
    print("HAI", c.name, len(ends), flush=True)
    path.with_suffix(".claim").unlink()


def bounds(panels, part, parts):
    lo = min(u[0] for u in panels.values())
    hi = max(u[1] for u in panels.values())
    assert 0 <= part < parts and hi > lo
    return lo + (hi - lo) * part // parts, lo + (hi - lo) * (part + 1) // parts


@torch.no_grad()
def shard(path, task, get, panels, identity, sha, scorer, part, parts):
    from ..time_adapt_score import FIELDS

    start, stop = bounds(panels, part, parts)
    begin = time.monotonic()
    err = 0.0
    chunks = []
    n = scorer.n
    for i in range(start, stop, n):
        x = get(np.arange(i, i + n).clip(max=stop - 1))
        scorer.x.copy_(x)
        scorer.graph.replay()
        out = scorer.result
        if i == start or i + n >= stop or (i - start) % (n * 512) == 0:
            err = max(
                err, fast.validate(out[:, :3], fast.predict(scorer.m, x, fast.full))
            )
        chunks.append(out.clone())
        if i == start + 30 * n:
            torch.cuda.synchronize()
            print(
                "rate",
                path.stem,
                round(n * 31 / (time.monotonic() - begin), 2),
                flush=True,
            )
    a = torch.cat(chunks)[: stop - start].cpu().numpy()
    assert a.shape == (stop - start, len(FIELDS)) and np.isfinite(a).all()
    np.testing.assert_allclose(a[:, 0], a[:, 5] + a[:, 6], atol=1e-6, rtol=1e-6)
    seconds = time.monotonic() - begin
    publish(
        path,
        dict(
            model=sha,
            tag="BaseS",
            task=task,
            input=identity,
            start=start,
            stop=stop,
            panels=panels,
            fields=FIELDS,
            seconds=seconds,
            error=err,
            peak=torch.cuda.max_memory_allocated(),
        ),
        values=a,
    )
    print(
        path.parent.parent.parent.name, path.stem, len(a), round(seconds, 3), flush=True
    )


@torch.no_grad()
def score_real(seed):
    from ..time_adapt_score import Scorer
    from ..innovation_real import entries

    c = Cell("real", "Time", seed, "Base")
    folder = c.work / "banks" / c.tag
    folder.mkdir(parents=True, exist_ok=True)
    m, sha = net(c)
    source(c, m, sha)
    last = None
    for task, get, panels, identity in entries("Z"):
        old = info(fast.OLD / "banks/D/Z" / (task + ".json"))
        assert old["input"] == identity and old["panels"] == panels
        parts = 6 if task == "SWAT" else 1
        for part in range(parts):
            path = folder / (task + ("" if parts == 1 else f"_{part}of6") + ".npz")
            lock = path.with_suffix(".claim")
            if path.with_suffix(".json").exists():
                continue
            try:
                lock.touch(exist_ok=False)
            except FileExistsError:
                continue
            if not path.with_suffix(".json").exists():
                start, _ = bounds(panels, part, parts)
                width = get(np.array([start])).shape[-1]
                if width != last:
                    scorer = Scorer(m, width, 96)
                    last = width
                shard(path, task, get, panels, identity, sha, scorer, part, parts)
            lock.unlink()


def worker(lane):
    assert lane in (0, 1, 2, 3)
    torch.set_num_threads(1)
    order = list(SEEDS[lane:] + SEEDS[:lane])
    while True:
        unfinished = []
        for seed in order:
            c = Cell("real", "Time", seed, "Base")
            b = c.work / "banks" / c.tag
            remain = 72 - len(list(b.glob("*.json")))
            if remain == 0 and (c.work / "holdout" / (c.tag + ".json")).exists():
                continue
            unfinished.append((remain - len(list(b.glob("*.claim"))), seed))
        if not unfinished:
            return
        if (
            lane < 3
            and unfinished[0][1] == order[0]
            and not (
                Cell("real", "Time", order[0], "Base").endpoint.with_name("done.json")
            ).exists()
        ):
            time.sleep(4)
            continue
        available = [
            (num, s)
            for num, s in unfinished
            if num > 0
            and Cell("real", "Time", s, "Base").endpoint.with_name("done.json").exists()
        ]
        if not available:
            if all(n <= 0 for n, s in unfinished):
                return
            time.sleep(5)
            continue
        score_real(max(available, key=lambda v: v[0])[1])


def synthetic():
    from .. import generic_mechanism as gm

    c = Cell("syn", "Time", 2025, "Base")
    assert c.endpoint.with_name("done.json").exists()
    # Process-local routing only. Original split, controls, calibration and scoring.
    gm.FILES = ROOT / "mechanism"
    gm.g.OUT = ROOT
    gm.model = lambda name: net(c)
    gm.g.network = lambda name, seed: net(c)
    gm.g.main("TimeBase", 2025)
    done = gm.FILES / "positive/TimeBase/done.json"
    if not done.exists():
        gm.strong("TimeBase")
    assert info(done)["model"] == digest(c.endpoint)


@torch.inference_mode()
def infer(weight, sha, windows, output, device, batch):
    """Verify checkpoint identity before delegating to the original full masked scorer."""
    if digest(weight) != sha:
        raise ValueError("Wrong endpoint digest")
    if batch < 1:
        raise ValueError("Batch must be positive")
    x = np.load(windows, allow_pickle=False)
    if not len(x):
        raise ValueError("No windows")
    out = fast.infer(weight, x, device, batch)
    assert np.isfinite(out).all()
    with Path(output).open("xb") as f:
        np.savez(f, official=out[:, 0], own=out[:, 1], joint=out[:, 2], checkpoint=sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("synthetic")
    sub.add_parser("real").add_argument("lane", type=int)
    p = sub.add_parser("infer")
    for name in ("weight", "sha", "windows", "output"):
        p.add_argument(name)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", default=16, type=int)
    args = vars(parser.parse_args())
    action = args.pop("action")
    {"real": worker, "synthetic": synthetic, "infer": infer}[action](**args)
