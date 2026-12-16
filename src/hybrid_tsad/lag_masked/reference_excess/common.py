"""Shared identities, conservative archives and the three fixed comparisons."""

import os
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
import pandas as pd
from ..conditional_validity import common as cv

OLD = cv.OLD
OUT = Path(os.environ.get("REX_OUT", "results/lag_masked_reference_excess_v1"))
LEGACY = Path(__file__).resolve().parents[4] / Path(
    "docs/experiments/lag_masked/range_restoration/innovation_read/relation_evidence/conditional_validity/tables"
)
if any(
    root.resolve() in (OUT.resolve(), *OUT.resolve().parents)
    or OUT.resolve() in root.resolve().parents
    for root in (OLD, cv.OUT, cv.INPUT)
):
    raise ValueError("Use a separate output tree")
PUB = OUT / "tables"
FIELDS = OUT / "fields"
BANK = OUT / "scores"
SHARD = OUT / "shards"
CONFIRM = 2066121600
WEAK = 83000000
MAIN = ("Time", "Uniform", "Excess")
COMPARISONS = (("Excess", "Uniform"), ("Excess", "Time"), ("Uniform", "Time"))
METRICS = ("AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr")
NAMES = ("old", "reference", "delta", "positive", "new", "rho2")


def table(name, rows, where=PUB):
    return cv.table(name, rows, where)


def write(path, d):
    path.parent.mkdir(exist_ok=True, parents=True)
    s = json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        assert path.read_text(encoding="utf8") == s, path
    else:
        path.write_text(s, encoding="utf8")


def describe(path):
    return dict(
        file=path.relative_to(OUT).as_posix(),
        sha256=cv.digest(path),
        bytes=path.stat().st_size,
    )


def hash_array(x):
    z = np.ascontiguousarray(x)
    return sha256(memoryview(z).cast("B")).hexdigest()


def config(seed):
    c = cv.read(OUT / "config" / f"{seed}.json")
    old = cv.cfg(seed)
    assert c["model"] == old["model"] and c["source_plan"] == old["source_plan"]
    return c


def subjects():
    return sorted(
        {k[5:].rsplit("_", 1)[0] for k in cv.index() if k.startswith("test_")}
    )


def domain(task):
    return (
        "SKAB"
        if task.startswith("sk_")
        else "SMD"
        if task.startswith("machine")
        else task
    )


def plans(task, panel):
    info = (
        pd.read_csv(LEGACY / "plan_index.csv")
        .set_index(["task", "panel"])
        .loc[task, panel]
    )
    path = cv.PLAN / f"{task}_{panel}.npz"
    assert cv.digest(path) == info.plan_sha
    assert cv.digest(cv.PLAN / f"{task}.npz") == info.covariates_sha
    with np.load(path) as p:
        assert list(p["bounds"]) == cv.axis(task)[2][panel]
        return dict(p)


def cut(x):
    x = np.array(x)
    k = int(np.ceil(0.95 * (len(x) + 1))) - 1
    return np.sort(x, axis=0)[k]


def iqr(x):
    lo, hi = np.quantile(x, [0.25, 0.75])
    return float(hi - lo)


def weights(t, parent, features):
    raw = np.quantile(features, 0.75, axis=(0, 1))
    q = np.maximum(raw, 0.01)
    r = (features[:32] / q).mean(-1)
    a, b = iqr(t), iqr(r)
    k = max(a, 1e-6) / max(b, 1e-6)
    return dict(
        scale=q.tolist(),
        q75=raw.tolist(),
        floor=(raw < 0.01).tolist(),
        iqr_time=a,
        iqr_branch=b,
        k=k,
        scaled_iqr=k * b,
        degenerate=bool(b == 0),
        method=parent,
    )


def regions(x):
    """Use Float64 for signed summaries, retain original Float32 local feature banks."""
    y = np.asarray(x, dtype=float)
    quant = np.quantile(y, [0.05, 0.5, 0.95, 0.99], axis=0)
    return dict(
        mean=y.mean(0),
        neg=(y < 0).mean(0),
        zero=(y == 0).mean(0),
        pos=(y > 0).mean(0),
        positive=y.clip(min=0).mean(0),
        negative=y.clip(max=0).mean(0),
        p05=quant[0],
        median=quant[1],
        p95=quant[2],
        p99=quant[3],
    )
