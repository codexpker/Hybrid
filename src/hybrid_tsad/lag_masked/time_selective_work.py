"""Resume independent U4 workers by job receipt. No target labels."""

import sys
import time
import pandas as pd
import numpy as np
import torch
from . import time_balance_probe as pp, time_balance_score as score
from .time_selective import (
    ref,
    ROOT,
    JOBS,
    checkpoint,
    folder,
    bank,
    base,
    plan_weights,
    read,
    digest,
    write,
    prepare,
)


def probe(d, s, k):
    start = time.monotonic()
    pp.tr.E.configure(44000 + s)
    src = pp.Source()
    dest = folder(d, s, k)
    assert digest(checkpoint(d, s, k)) == read(dest / "done.json")["checkpoint"]
    w = plan_weights(d, s)
    pool = ref.Pool(d)
    windows, channels, steps = [], [], []
    pp.probe(
        d, s, k, pool, src, windows, channels, steps, checkpoint=checkpoint, weights=w
    )
    rows = {
        "validation": [pp.normal(d, s, k, src, checkpoint=checkpoint)],
        "steps": steps,
        "windows": windows,
        "channels": channels,
        "energy": list(pp.energy_grid(d, s, k, pool, checkpoint=checkpoint, weights=w)),
    }
    for name, items in rows.items():
        a = pd.DataFrame(items)
        assert np.isfinite(a.select_dtypes("number")).all().all()
        a.to_csv(dest / (name + ".csv"), index=False)
    assert set(pool.names) == set(row["task"] for row in windows)
    write(
        dest / "probe.json",
        dict(
            seconds=time.monotonic() - start,
            windows=len(windows),
            channels=len(channels),
            snapshot_version=2,
        ),
    )


def queue(phase):
    for i, j in enumerate(JOBS):
        d, s, k = j
        dest = folder(*j)
        if phase == "train" and i not in (4, 5):
            continue
        if phase == "post" and d != "PSM":
            continue
        result = (
            dest
            / {"post": "post.json", "probe": "probe.json", "train": "done.json"}[phase]
        )
        if result.exists():
            continue
        if phase == "train" and not (dest / "adapt.json").exists():
            continue
        if phase == "probe" and not (dest / "done.json").exists():
            continue
        claim = ROOT / f"{phase}{i}.claim"
        try:
            claim.touch(exist_ok=False)
        except FileExistsError:
            continue
        if result.exists():
            claim.unlink()
            continue
        print(phase, j, flush=True)
        if phase == "post":
            prepare(*j, explain=True)
        if phase == "train":
            base.run(*j, selective=(ROOT, dest, plan_weights(d, s)))
        if phase == "probe":
            probe(*j)
        assert result.exists()
        write(ROOT / f"{phase}{i}.receipt", dict(sha=digest(result)))
        claim.unlink()


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "score":
        score.run(jobs_list=JOBS, folder=folder, checkpoint=checkpoint, bank=bank)
    else:
        queue(sys.argv[1])
