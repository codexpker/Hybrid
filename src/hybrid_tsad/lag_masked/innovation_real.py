"""Label-free streaming banks. Share a captured scoring graph across equal widths."""

import sys
import time
import numpy as np
import pandas as pd
import torch
from .data import Target, tasks, gather, write, digest
from .fusion_normal import SK, skdata
from .guided_real import source_blocks, calibration
from .guided_score import evaluation_masks
from .innovation_train import load, Run, OUT, old
from .innovation_model import PeerRead
from .innovation_suffix import Suffix
from .innovation_predict import signals


def capture(m, x, params):
    mask = evaluation_masks(x.size(-1), x.device)

    def call():
        return signals(x, m, mask, params)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()

    def run(data):
        x.copy_(data)
        graph.replay()
        return {k: v.clone() for k, v in out.items()}

    run.keepalive = call
    return run


def entries(mode):
    for name in tasks() if mode == "Z" else ["PSM"]:
        t = Target(name)
        p = t.panels if mode == "Z" else dict(query=t.panels["query"])
        yield name, t.get, p, t.identity["numeric"]
    if mode == "Z":
        for r in pd.read_csv(SK / "segments.csv").itertuples():
            if r.scored:
                series = skdata(r.file)
                yield (
                    f"sk_{r.segment}",
                    lambda idx: gather(series, idx),
                    dict(public=[int(r.start + 191), int(r.stop)]),
                    r.file,
                )


@torch.no_grad()
def run(cell, mode, bench=False, bs=64, shard=None):
    old.setup(2025)
    stage = "source" if mode == "Z" else mode
    p = Run.endpoint(cell, stage, "PSM" if mode == "U" else None) / (
        "selected.pt" if mode == "Z" else "final.pt"
    )
    m, _ = load(p)
    sha = digest(p)
    root = OUT / "banks" / cell / ("bench" if bench else mode)
    root.mkdir(exist_ok=True, parents=True)
    if bench:
        from .fusion_normal import calib

        par = calib("B1")
    else:
        info = calibration(m, source_blocks(), root / "source.pt", sha)
        par = info["params"]
    m.read.__class__ = Suffix
    callback = None
    width = None
    for name, get, panels, numeric in entries(mode):
        if bench and name not in ("PSM", "SWAT", "machine-1-1"):
            continue
        if shard is not None:
            # Resume an interrupted lane in disjoint sets on spare devices.
            suffix = int(name.split("-")[-1]) if name.startswith("machine-3-") else 0
            if (0 if suffix <= 4 else (1 if suffix <= 8 else 2)) != shard:
                continue
        dest = root / (name + ".npz")
        if dest.with_suffix(".json").exists():
            continue
        begin = time.perf_counter()
        lo = min(a for a, b in panels.values())
        hi = max(b for a, b in panels.values())
        if bench:
            hi = min(hi, lo + bs * 40)

        def windows(i):
            return get(np.arange(i, i + bs).clip(max=hi - 1))

        full = (cell == "B" and name == "machine-2-9") or "--full" in sys.argv
        m.read.__class__ = PeerRead if full else Suffix
        probe = windows(lo)
        if not full and width != probe.shape[-1]:
            if width is not None:
                del callback
            width = probe.shape[-1]
            callback = capture(m, probe.clone(), par)
        torch.cuda.synchronize()
        start = time.perf_counter()
        pieces = []
        err = 0.0
        for j, i in enumerate(range(lo, hi, bs)):
            x = windows(i)
            res = (
                signals(x, m, evaluation_masks(x.size(-1), x.device), par)
                if full
                else callback(x)
            )
            if not full and (j % 256 == 0 or i + bs >= hi):
                m.read.__class__ = PeerRead
                ref = signals(x, m, evaluation_masks(width, x.device), par)
                m.read.__class__ = Suffix
                for key in res:
                    torch.testing.assert_close(res[key], ref[key], rtol=2e-5, atol=2e-5)
                err = max(err, float((res["scores"] - ref["scores"]).abs().max()))
            pieces.append(res)
            if j == 20:
                torch.cuda.synchronize()
                print(
                    name,
                    "rate",
                    bs * (j + 1) / (time.perf_counter() - start),
                    flush=True,
                )
        parts = {
            k: torch.cat([v[k] for v in pieces])[: hi - lo].cpu().numpy() for k in res
        }
        assert all(np.isfinite(v).all() for v in parts.values())
        elapsed = time.perf_counter() - start
        print(name, hi - lo, err, elapsed, (hi - lo) / elapsed, flush=True)
        if not bench:
            np.savez(dest, **parts)
            write(
                dest.with_suffix(".json"),
                dict(
                    panels=panels,
                    start=lo,
                    stop=hi,
                    input=numeric,
                    cell=cell,
                    stage=mode,
                    model=sha,
                    sha=digest(dest),
                    max_discrepancy=err,
                    channels=probe.size(-1),
                    full=full,
                    seconds=elapsed,
                    wall=time.perf_counter() - begin,
                    cut=info["threshold"][[0, 1, 5]].tolist(),
                    batch=bs,
                ),
            )
        del parts, pieces


if __name__ == "__main__":
    run(
        sys.argv[1],
        sys.argv[2],
        "bench" in sys.argv,
        shard=int(sys.argv[4])
        if len(sys.argv) > 4 and sys.argv[3] == "shard"
        else None,
    )
