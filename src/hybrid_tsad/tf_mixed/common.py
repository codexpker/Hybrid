from pathlib import Path
import numpy as np
from ..tf_pool.common import YEARS, read, digest

ROOT = Path("results/tf_mixed_1218_v7")
OUT = ROOT / "release"
PLAN = Path(__file__).with_name("plan.json")
CFG = read(PLAN)
DOM = tuple(CFG["query"])
ARMS = CFG["arms"]
MEAN = "2026-27"
N = CFG["slots"]


def folder(y):
    return ROOT / str(y)


def locked():
    d = read(ROOT / "lock.json")
    assert d["config"] == CFG and d["plans"] == digest(ROOT / "plans.npz")
    return d


def score(x, r):
    z, o, j = x[..., 0], x[..., 1], x[..., 2]
    return z + (float(r[0]) - 1) * o + (float(r[1]) - 1) * j


def save(name, rows):
    import pandas as pd

    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.17g")


def table(name):
    import pandas as pd

    return pd.read_csv(
        OUT / (name + ".csv"), dtype={"seed": str}, float_precision="round_trip"
    )


def interval(v):
    return dict(zip(("lo", "hi"), np.nanpercentile(v, [2.5, 97.5])))


def byseed(v):
    return {**dict(zip(map(str, YEARS), v)), MEAN: (v[1] + v[2]) / 2}
