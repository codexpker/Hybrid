"""Four disjoint contiguous shards. Never import labels during scoring."""

import sys
import time
import json
import torch
import numpy as np
import pandas as pd
from ..conditional_local.evaluate import Score, entries, g, named, summarize
from ..lag_masked.data import write, digest
from .train import FOLDER, load


def bounds(a, b, k):
    return a + (b - a) * k // 4, a + (b - a) * (k + 1) // 4


def mechanisms(net, lane):
    timing = g.timing
    timing.CLEAN = (*timing.CLEAN[:2], 2026137000)
    timing.BANKS = (*timing.BANKS[:2], ("confirm", 2026135000, 2026136000))
    score = Score(net, 8)
    rows = []

    def record(kind, bank, cells, ids):
        values = []
        for x in cells:
            z = (
                torch.cat(
                    [
                        score(t)
                        for t in torch.as_tensor(
                            x, dtype=torch.float32, device="cuda"
                        ).split(score.batch)
                    ]
                )
                .cpu()
                .numpy()
            )
            values.append([z[np.arange(len(z)), ids[:, 4] + 1], z[:, 0]])
        for level, a in zip(["local", "system"], zip(*values)):
            for direction, pair in named(np.stack(a), kind).items():
                rows.append(
                    dict(
                        lag=lag,
                        sigma=sig,
                        bank=bank,
                        kind=kind,
                        level=level,
                        direction=direction,
                        **summarize(pair, kind == "timing"),
                    )
                )

    for k, (lag, sig) in enumerate(g.STRATA):
        if k % 4 != lane:
            continue
        for j in range(3):
            cells, perm, *_ = timing.inputs(j, lag, sig)
            record("timing", j, cells[:4], perm.argsort(1))
        x, ids = g.batch(65000000 + k * 100000, 1024, k)
        record(
            "weak",
            0,
            [g.edit(x, ids[:, [0, 4]], sign * 0.35 * sig, 8) for sign in (0, 1, -1)],
            ids,
        )
    pd.DataFrame(rows).to_csv(FOLDER / f"mech{lane}.csv", index=False)


@torch.no_grad()
def run(lane, *, folder=FOLDER, loader=load, include_mechanisms=True):
    assert lane in range(4)
    dest = folder / f"lane{lane}"
    dest.mkdir(exist_ok=True)
    assert not (dest / "done.json").exists()
    start = time.monotonic()
    net = loader()
    if include_mechanisms:
        mechanisms(net, lane)
        print("mechanisms complete", time.monotonic() - start)
    prev = None
    rows = []
    for task, get, panels, identity in entries("Z"):
        a, b = bounds(*panels["public"], lane)
        c = get(np.array([a])).shape[-1]
        if c != prev:
            score = Score(net, c)
            prev = c
        pieces = []
        for i in range(a, b, score.batch):
            pieces.append(score(get(np.arange(i, min(i + score.batch, b))))[:, 0])
        z = torch.cat(pieces).cpu().numpy()
        assert len(z) == b - a and np.isfinite(z).all()
        path = dest / (task + ".npy")
        np.save(path, z)
        rows.append(
            dict(task=task, start=a, end=b, sha=digest(path), identity=identity)
        )
        print(task, a, b, time.monotonic() - start)
    assert len(rows) == 67
    write(
        dest / "done.json",
        dict(
            model=digest(folder / "Z.pt"),
            records=rows,
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


def merge(*, folder=FOLDER, include_mechanisms=True):
    meta = json.loads((folder / "Z.json").read_text())
    assert meta["sha"] == digest(folder / "Z.pt")
    parts = []
    for lane in range(4):
        doc = json.loads((folder / f"lane{lane}/done.json").read_text())
        assert doc["model"] == meta["sha"]
        parts.append({r["task"]: r for r in doc["records"]})
    dest = folder / "Z"
    dest.mkdir(exist_ok=True)
    for task, _, panels, identity in entries("Z"):
        chunks = []
        for lane, records in enumerate(parts):
            p = folder / f"lane{lane}" / (task + ".npy")
            r = records[task]
            assert (r["start"], r["end"]) == bounds(*panels["public"], lane)
            assert digest(p) == r["sha"] and r["identity"] == identity
            chunks.append(np.load(p))
        np.save(dest / (task + ".npy"), np.concatenate(chunks))
    if not include_mechanisms:
        return
    c = pd.concat([pd.read_csv(folder / f"mech{i}.csv") for i in range(4)])
    assert (
        len(c) == 216
        and not c.duplicated(
            ["kind", "bank", "lag", "sigma", "level", "direction"]
        ).any()
    )
    c.to_csv(folder / "mechanisms.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]))
