"""Sealed U4 analysis. Previous scores are read only for paired event decompositions."""

from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .time_selective import (
    ref,
    ROOT,
    JOBS,
    checkpoint,
    folder,
    bank,
    read,
    write,
    digest,
    weight,
    COLS,
    WEIGHTS,
)
from . import time_balance_collect as old

TAB = ROOT / "tables"
COLUMNS = COLS + WEIGHTS


def sealed():
    for j in JOBS:
        p = folder(*j)
        info = read(p / "done.json")
        assert info["steps"] == 2000 and info["checkpoint"] == digest(checkpoint(*j))
        assert info["adapt_sha"] == digest(p / "adapt.npz")
        assert info["source"] == 1 and not info["balance"]


def archive():
    sealed()
    old.archive(
        ROOT=ROOT,
        TAB=TAB,
        checkpoint=checkpoint,
        ARMS=("U4",),
        STAGES=("Z", "S", "U4"),
        filename="Selective.zip",
        note="Includes Z, S and six U4 endpoints. Optional weight audit using S only (output columns are the fit file features, followed by self, cross, view and combined weight)\n\n    PYTHONPATH=src python -m hybrid_tsad.lag_masked.time_selective_weight models/2025/S.pt fit2025.json windows.npy audit.npy cpu\n\n",
        example="PSM-U4",
        extras=[
            (
                Path(__file__).with_name("time_selective_weight.py"),
                "src/hybrid_tsad/lag_masked/time_selective_weight.py",
            )
        ]
        + [(ROOT / f"fit{s}.json", f"fit{s}.json") for s in ref.SEEDS],
    )
    for name in ("validation", "steps", "windows", "channels", "energy"):
        table = pd.concat([pd.read_csv(folder(*j) / (name + ".csv")) for j in JOBS])
        table.to_csv(TAB / (name + ".csv"), index=False)
    pd.DataFrame(
        [
            dict(domain=d, seed=s, stage=k, **read(folder(d, s) / "probe.json"))
            for d, s, k in JOBS
        ]
    ).to_csv(TAB / "probes.csv", index=False)


def evaluate(arg):
    return old.evaluate(
        arg, stages=("U4",), bank=bank, checkpoint=checkpoint, prior=old.STAGES
    )


def results():
    sealed()
    jobs = []
    val = pd.read_csv(TAB / "validation.csv")
    for d, s, k in JOBS:
        h = val[(val.domain == d) & (val.seed == s)].iloc[0]
        assert h.checkpoint == digest(checkpoint(d, s, k))
        for t in ref.members(d):
            assert bank(d, s, k, t).with_suffix(".json").exists()
            jobs.append((d, s, t, {k: h.cut}))
    with ProcessPoolExecutor(6) as pool:
        items = list(pool.map(evaluate, jobs))
    for name in items[0]:
        frame = pd.DataFrame([r for v in items for r in v[name]])
        frame.to_csv(TAB / (name + ".csv"), index=False)
        print(name, len(frame), flush=True)


def extract(d, s, k, name):
    p = folder(d, s, k)
    a = p / (name + ".npz")
    info = read(a.with_suffix(".json"))
    assert info["sha"] == digest(a) and info["teacher"] == digest(checkpoint(d, s, "S"))
    fit = read(ROOT / f"fit{s}.json")
    assert info["fit"] == digest(ROOT / f"fit{s}.json")
    pool = ref.Pool(d)
    with np.load(a) as f:
        keys = f["keys"]
        np.testing.assert_array_equal(weight(f["values"], fit), f["weights"])
        df = pd.DataFrame(np.column_stack([f["values"], f["weights"]]), columns=COLUMNS)
        df["task"] = np.array(pool.names)[keys[:, 0]]
        df["end"] = keys[:, 1]
        if name == "adapt":
            slots = f["slots"].ravel()
            np.testing.assert_array_equal(
                keys[slots], np.stack([pool.ids.ravel(), pool.ends.ravel()], 1)
            )
            df["exposures"] = np.bincount(slots)
            assert df.exposures.sum() == 32000
            curve = pd.read_csv(TAB / "training.csv")
            r = curve[(curve.domain == d) & (curve.seed == s)]
            np.testing.assert_allclose(
                r.mean_weight,
                df.w.to_numpy()[slots].reshape(2000, 16).mean(1)[r.step - 1],
                atol=2e-7,
            )
        else:
            assert d == "PSM"
            np.testing.assert_array_equal(
                keys[:, 1], np.arange(*pool.details[d]["query"])
            )
            df["exposures"] = 0
    df["domain"] = d
    df["seed"] = s
    df["G"] = df.own2 - df.joint2
    return df, info


def audit(adapt_only=False):
    sealed()
    frames = []
    receipts = []
    for j in JOBS:
        for name in (
            ["adapt", "post"] if j[0] == "PSM" and not adapt_only else ["adapt"]
        ):
            data, info = extract(*j, name)
            receipts.append(dict(**info, role=name))
            for t, x in data.groupby("task"):
                truth = np.asarray(old.labels(t)) > 0
                end = x.end.to_numpy()
                x = x.copy()
                x["contaminated"] = ~old.clean(truth, end)
                x["event_endpoint"] = truth[end]
                assert not (x.event_endpoint & ~x.contaminated).any()
                x["event_start"] = -1
                for left, right in old.events(truth):
                    x.loc[(end >= left) & (end < right), "event_start"] = left
                if name == "post":
                    # Clip the first ongoing event to the same QUERY boundary
                    # used by the formal bank before building episode keys.
                    for left, right in old.events(truth[end]):
                        x.loc[x.index[left:right], "event_start"] = end[left]
                    for stage in ("S", "U0", "U1", "U3", "U4"):
                        path = bank(j[0], j[1], stage, t)
                        meta = read(path.with_suffix(".json"))
                        assert (
                            digest(path) == meta["sha"]
                            and meta["start"] == end.min()
                            and meta["stop"] == end.max() + 1
                        )
                        with np.load(path) as f:
                            v = f["values"].astype(float)
                        x[stage + "_joint"] = v[:, 4]
                        x[stage + "_G"] = v[:, 3] - v[:, 4]
                        x[stage + "_rank"] = old.side(v[:, 0], v[~truth[end], 0])
                frames.append(x.assign(role=name))
    if adapt_only:
        return pd.concat(frames, ignore_index=True)
    write(TAB / "inference.json", receipts)
    # Restricted per-window derivatives stay with the original plans.
    df = pd.concat(frames, ignore_index=True)
    df.to_pickle(ROOT / "audit.pkl")
    print(df.groupby(["role", "domain", "seed"]).size())


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        {"archive": archive, "results": results, "audit": audit}[name]()
