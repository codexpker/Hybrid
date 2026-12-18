"""All paired comparisons are seed-matched. Keep the development run separate."""

import numpy as np
import pandas as pd
from .common import ROOT, YEARS, CFG
from .scores import PRIMARY, TF, CONTROLS, ALL

OUT = ROOT / "release"
MEAN = "2026-27"
N = CFG["public"]["boot"]
FOCUS = ["SMD", "SKAB"]
DOMAINS = [*FOCUS, "PSM", "SWAT"]


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.17g")


def table(name):
    return pd.read_csv(
        OUT / (name + ".csv"), float_precision="round_trip", dtype={"seed": str}
    )


def mean_new(df, keys, cols=None):
    group = df[df.seed.astype(str).isin(["2026", "2027"])].groupby(keys, dropna=False)
    assert group.size().eq(2).all()
    if cols:
        group = group[cols]
    return group.mean(numeric_only=True).reset_index().assign(seed=MEAN)


def add_mean(df, keys, cols=None):
    df = df.copy()
    df["seed"] = df.seed.astype(str)
    return pd.concat([df, mean_new(df, keys, cols)], ignore_index=True)


def pairs():
    comparisons = [(k, TF) for k in PRIMARY[1:] + CONTROLS]
    comparisons += [
        ("B0", "A0"),
        ("B1", "B0"),
        ("B2", "B1"),
        ("B2", "B0"),
        ("A1", "A0"),
        ("B2", "A1"),
        ("B1Pool", "B1"),
        ("B2", "B1Pool"),
        ("B3", "B2"),
        ("B3", "B0"),
        ("B3", "B2-end"),
        ("B2-end", "B2"),
        ("W", "W1"),
    ]
    comparisons += [("B2", k) for k in ("noOwn", "noJoint", "noBoth")]
    comparisons += [(k, "A0") for k in ("back16", "backOther", "L32", "error32")]
    comparisons += [
        (k, b) for k in ("B0", "B1", "B2", "B3") for b in ("T0.Res4", "AR16.ResMS")
    ]
    return comparisons


def interval(x):
    a, b = np.nanpercentile(x, [2.5, 97.5])
    return dict(lo=a, hi=b)


def seed_values(rows):
    return {**{str(k): v for k, v in zip(YEARS, rows)}, MEAN: (rows[1] + rows[2]) / 2}


def contrasts(a):
    for m in ALL:
        yield m, "self", a[m]
    for m, b in pairs():
        yield m, b, a[m] - a[b]
    yield "interaction", "Pool", (a["B2"] - a["B1"]) - (a["A1"] - a["A0"])
