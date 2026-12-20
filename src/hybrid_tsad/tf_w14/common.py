"""Post-seal utilities. Shared components have no replicate seed."""

import time
import sys
from pathlib import Path
import subprocess
import ctypes
import numpy as np
import pandas as pd
from .plan import read, write, digest, ROOT, OUT, MAIN, SRC, SEEDS, COMPARISONS, real
from .model import FULL, VAR, PROBES
from ..tf_pool import mechanisms as old


def start(task):
    complete = read(ROOT / "complete.json")
    assert complete["seal"] == digest(ROOT / "seal.json") and complete[
        "replay"
    ] == digest(ROOT / "replay.json")
    assert time.time() >= complete["stamp"]
    seal = read(ROOT / "seal.json")
    assert digest(ROOT / "lock.json") == seal["lock"] and time.time() > seal["stamp"]
    assert all(digest(ROOT / (job + ".json")) == h for job, h in seal["jobs"].items())
    OUT.mkdir(exist_ok=True)
    return dict(
        start=time.time(),
        task=task,
        seal=digest(ROOT / "seal.json"),
        code=digest(Path(sys.argv[0])),
    )


def finish(receipt):
    receipt["seconds"] = time.time() - receipt["start"]
    write(OUT / (receipt["task"] + ".json"), receipt)
    print(receipt["task"], receipt["seconds"], flush=True)


def save(name, df):
    df = pd.DataFrame(df)
    big = len(df) > 8500
    dest = OUT / (name + (".csv.gz" if big else ".csv"))
    df.to_csv(
        dest,
        index=False,
        float_format="%.16g",
        compression=dict(method="gzip", mtime=0, compresslevel=3) if big else None,
    )
    return df


def load(name):
    a = OUT / (name + ".csv")
    return pd.read_csv(
        a if a.exists() else a.with_suffix(".csv.gz"), float_precision="round_trip"
    )


def combine(df, keys, fields):
    x = df[df.seed.isin(["2026", "2027"])].groupby(keys, as_index=False)
    assert x.size()["size"].eq(2).all()
    return pd.concat([df, x[fields].mean().assign(seed=MAIN)], ignore_index=True)


def thresholds(k):
    return read(ROOT / f"full{k}.json")["data"]["cuts"]


def kernel(task):
    folder = SRC.parent
    so = ROOT / (task + ".so")
    subprocess.run(
        [
            "g++",
            "-O3",
            "-fPIC",
            "-shared",
            str(folder / "tf_five/block.cpp"),
            str(folder / "tf_five/volume.cpp"),
            str(folder / "tf_pool/paired.cpp"),
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    real.KERNEL = lib.blocks
    real.VOLUME = lib.volumes
    for f in (real.KERNEL, real.VOLUME):
        f.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
        f.restype = None
    old.KERNEL = lib.paired
    old.KERNEL.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    old.KERNEL.restype = None


def contrasts(names):
    for prefix in ["", "Z0.", "F.", "local."]:
        if prefix + "Old" not in names:
            continue
        for name, cols in COMPARISONS.items():
            yield prefix + name, [(prefix + n, c) for n, c in cols]
        for n in VAR + ["off"]:
            if n not in ("Old", "D01") and prefix + n in names:
                yield prefix + n + "-Old", [(prefix + n, 1), (prefix + "Old", -1)]
    if "Z0.D01" in names:
        yield "Z0.D01-F.Old", [("Z0.D01", 1), ("F.Old", -1)]
        yield "F.D01-Z0.D01", [("F.D01", 1), ("Z0.D01", -1)]


def ci(data, keys, base, rows, only=None):
    for name, terms in contrasts(data):
        if only and name not in only:
            continue
        x = sum(data[n] * c for n, c in terms)
        for j, key in enumerate(keys):
            v = x[1:, j]
            v = v[np.isfinite(v)] if np.isfinite(x[0, j]) else []
            lo, hi = np.quantile(v, [0.025, 0.975]) if len(v) else (np.nan, np.nan)
            rows.append(
                dict(
                    **base,
                    contrast=name,
                    metric=key,
                    delta=x[0, j],
                    low=lo,
                    high=hi,
                    valid=len(v),
                )
            )


def average_files(bag, domain, files):
    w = real.counts(len(files), 91219102 + (domain == "SKAB"))
    out = {}
    for name in next(iter(bag.values())):
        x = np.stack([bag[f][name] for f in files])
        n = w @ np.isfinite(x).astype(float)
        out[name] = (w @ np.nan_to_num(x)) / np.where(n, n, np.nan)
    return out


def columns():
    for i, m in enumerate(VAR + PROBES):
        yield "shared", m, 0, i
    for j, k in enumerate(SEEDS):
        for i, m in enumerate(FULL):
            yield str(k), m, j, 12 + i
