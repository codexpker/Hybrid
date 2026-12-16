"""Shared paths and identity checks. Arrays stay in the private research tree."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

OLD = Path("results/lag_masked_relation_evidence_v1")
INPUT = Path("results/native_fraction_v1/inputs")
OUT = Path(
    os.environ.get(
        "CONDITIONAL_VALIDITY_OUT", "results/lag_masked_conditional_validity_v1"
    )
)
if OUT.resolve() in (OLD.resolve(), INPUT.resolve()):
    raise ValueError("Output cannot be a frozen input directory")
PUB = OUT / "tables"
PLAN = OUT / "plans"
LAYER = OUT / "layers"
SEEDS = (2025, 2026, 2027)
NREP = 2000
BLOCK = 1536
PATCH = 16
W = 192
WIDTHS = (0.5, 0.25)
ROOT = 20261216
COMP = ("end", "abs", "sum", "diff")
COV = ("d50", "d90", "relative90", "rms90", "sd90", "fraction")
INDEX = "f342d2b1e5017aca87de27a322b2fd2a64e83a9c49115538a968b7cf1fc95d11"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def table(name, rows, dest=PUB):
    dest.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    assert len(frame), name
    f = dest / (name + ".csv")
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    frame.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, f)
    return frame


def archive(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Assert that another pass has not silently modified an analysis input.
    if path.exists():
        with np.load(path) as old:
            assert set(old) == set(data), path
            for k, v in data.items():
                assert np.array_equal(old[k], v, equal_nan=True), (path, k)
    else:
        tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, **data)
        os.replace(tmp, path)
    return digest(path)


@lru_cache(None)
def index():
    f = OLD / "index.json"
    assert digest(f) == INDEX
    banks = read(f)["banks"]
    entries = {b["file"]: b for b in banks}
    assert len(entries) == len(banks) == 415
    return entries


def entries(task):
    data = sorted(
        (row for name, row in index().items() if name.startswith(f"test_{task}_")),
        key=lambda row: row["start"],
    )
    assert data and all(a["stop"] == b["start"] for a, b in zip(data, data[1:]))
    assert all(
        a["input"] == data[0]["input"] and a["panels"] == data[0]["panels"]
        for a in data
    )
    return data


def tasks():
    names = sorted(
        {
            key.rsplit("_", 1)[0][5:]
            for key in index()
            if key.startswith("test_machine-")
        }
    )
    assert len(names) == 28
    return ["PSM"] + names


def axis(task):
    blocks = entries(task)
    return blocks[0]["start"], blocks[-1]["stop"], blocks[0]["panels"]


def signal(task):
    d = INPUT / task
    meta = read(d / "identity.json")
    assert meta["origin"] == 0
    assert digest(d / "numeric.npy") == meta["numeric"] == entries(task)[0]["input"]
    assert meta["panels"] == axis(task)[2]
    return np.load(d / "numeric.npy", mmap_mode="r")


def bank(name):
    p = OLD / (name + (".npz" if name.startswith("score_") else ".npy"))
    assert digest(p) == index()[name]["sha"], name
    return np.load(p)


def cfg(seed, status="S"):
    o = read(OLD / f"{seed}_{status}.json")
    assert (
        o["seed"] == seed
        and len(o["weights"]) == 4
        and min(o["scale"]) > 0
        and o["k"] > 0
    )
    assert abs(sum(o["weights"]) - 1) < 1e-6
    return o


def factors(seed):
    c = cfg(seed)
    return np.asarray(c["scale"]), c["k"], np.asarray(c["weights"])


def generator(tag):
    seed = int.from_bytes(
        hashlib.sha256(str(tag).encode("utf8")).digest()[:8], "little"
    )
    return np.random.default_rng([ROOT, seed])


def win(delta):
    return (delta > 0).astype(float) + (delta == 0) * 0.5


def close(x, y, tol=1e-5):
    diff = np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)))
    if not np.isfinite(diff) or diff > tol:
        raise ValueError(f"Frozen output differs by {diff:.9g} (tolerance {tol:g})")
    return float(diff)


def mean_event(values, events):
    idx, n = np.unique(events, return_counts=True)
    # Each event carries one unit of mass.
    first = np.r_[0, np.cumsum(n)[:-1]]
    assert np.all(events[1:] >= events[:-1])
    return np.add.reduceat(values, first, axis=0) / n.reshape(
        (-1,) + (1,) * (values.ndim - 1)
    )
