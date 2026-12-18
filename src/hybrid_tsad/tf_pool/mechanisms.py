"""Joint background resampling across endpoints, directions, lengths and seeds."""

import ctypes
import subprocess
from pathlib import Path
import time
import multiprocessing as mp
import numpy as np
import pandas as pd
from ..conditional_response.diagnostics import g
from ..tf_multiscale.stats import rates
from ..conditional_response.campaign import wait
from ..conditional_response.mechanism_report import summarize, named
from .common import ROOT, YEARS, V3, folder, digest, read, write
from .scores import ALL, TF
from .stats import N, MEAN, save, add_mean, contrasts, interval, seed_values

FIELDS = ["auc", "ap", "fpr5", "tpr_at", "source_fpr", "source_tpr"]
WEAK = ["historical8", "confirm8", "confirm6", "confirm12"]


def compile_kernel():
    so = ROOT / "paired.so"
    subprocess.run(
        [
            "g++",
            "-shared",
            "-fPIC",
            "-O3",
            str(Path(__file__).with_name("paired.cpp")),
            "-o",
            str(so),
        ],
        check=True,
    )
    fn = ctypes.CDLL(str(so)).paired
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    fn.restype = None
    return fn


def bootstrap(pair, w, cut):
    a, b = pair
    values = np.r_[a.ravel(), b.ravel()].astype(float)
    assert np.isfinite(values).all() and not (
        a.size % w.shape[1] or b.size % w.shape[1]
    )
    idx = np.argsort(-values).astype(np.int32)
    v = values[idx]
    last = np.r_[v[:-1] != v[1:], True].astype(np.uint8)
    above = (v > cut).astype(np.uint8)
    output = np.empty((len(w), 6))
    assert w.dtype == np.int32 and w.flags.c_contiguous
    KERNEL(
        idx.ctypes.data,
        last.ctypes.data,
        above.ctypes.data,
        w.ctypes.data,
        w.shape[1],
        a.size,
        len(v),
        len(w),
        output.ctypes.data,
    )
    return output


def load():
    global KERNEL, DATA, TH, INDEX, U, W, M
    KERNEL = compile_kernel()
    rng = np.random.default_rng(121804)

    def weights(n):
        return np.vstack(
            [np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=N)]
        ).astype(np.int32)

    U = weights(256)
    W = {n: [weights(n) for k in range(6)] for n in [1024, 2048]}
    rng = np.random.default_rng(121800)
    M = [weights(96) for _ in range(3)]
    # Include ties, duplicates and a zero-weight positive group in the kernel check.
    from ..tf_balance.analysis import boot

    r = rng.integers(0, 20, size=(4, 96)).astype(float)
    for a, b in [(r[:2], r[2:]), (r[0], r[1:3])]:
        v = bootstrap((a, b), M[0], 15.0)
        np.testing.assert_allclose(v[:, 0], boot((a, b), M[0][1:]), atol=1e-12)
        for i in (0, 1, 5, 8, 22):
            pair = tuple(np.repeat(x, M[0][i], axis=-1) for x in (a, b))
            stats = {**summarize(pair, False), **rates(*pair, 15.0)}
            np.testing.assert_allclose(v[i], [stats[k] for k in FIELDS], atol=1e-12)
    TH = {}
    DATA = {}
    for year in YEARS:
        p = folder(year)
        x = read(p / "controlled.json")
        assert x["stamp"] == digest(p / "frozen.json") and x["sha"] == digest(
            p / "controlled.npz"
        )
        assert x["names"] == list(ALL)
        DATA[year] = dict(np.load(p / "controlled.npz"))
        TH[year] = read(p / "frozen.json")["thresholds"]
    INDEX = {}
    for i, (pos, sign, task, cell) in enumerate(DATA[2025]["labels"]):
        a = INDEX.setdefault((task, cell, int(sign)), [])
        assert len(a) == int(pos)
        a.append(i)
    for year in YEARS[1:]:
        for key, a in DATA[2025].items():
            z = DATA[year][key]
            if key == "labels" or key.startswith("ideal"):
                assert np.array_equal(a, z)
            else:
                for m in ("W", "W1"):
                    assert np.array_equal(a[ALL.index(m)], z[ALL.index(m)])
    legacy = read(V3 / "controlled.json")
    old = dict(np.load(V3 / "controlled.npz"))
    errors = {}
    for m, prev in [("B0", "back32"), ("A0", "AR-MS.ResMS"), (TF, TF)]:
        i, j = ALL.index(m), legacy["names"].index(prev)
        diff = []
        for k in range(6):
            diff.append(abs(DATA[2025][f"historical8_{k}"][i] - old[f"w{k}"][j]).max())
            for bank in range(3):
                key = f"t{k}_{bank}"
                diff.append(abs(DATA[2025][key][i, :, :, :4] - old[key][j]).max())
        diff.append(abs(DATA[2025]["ctrl"][i] - old["ctrl"][j]).max())
        errors[m] = float(max(diff))
    print("controls vs V3", errors)
    assert max(errors.values()) < 0.002
    return errors


def one(j):
    seed, m = j
    data = DATA[seed]
    i = ALL.index(m) if m in ALL else None
    rows = []
    draws = {}
    shifts = []

    def pair(task, direction, level, p, w, k=-1, bank=-1):
        a, b = p
        cut = TH[seed][m] if level == "system" and i is not None else np.inf
        z = bootstrap(p, w, cut)
        rec = dict(zip(FIELDS, z[0]))
        if cut == np.inf:
            rec.update(source_fpr=np.nan, source_tpr=np.nan)
        if i is None or (i == 0 and k in (0, -1)):
            prior = summarize(p, False)
            check = rates(*p, cut)
            assert (
                abs(prior["auc"] - rec["auc"]) < 1e-9
                and abs(prior["ap"] - rec["ap"]) < 1e-9
            )
            assert abs(check["tpr_at"] - rec["tpr_at"]) < 1e-9
        lag, sigma = g.STRATA[k] if k >= 0 else (0, 0)
        key = (task, direction, level)
        size = len(w) - 1
        # Store draws only for stratified task means, never pool different strata.
        keep = 6 if task in WEAK and level == "system" else 1
        if key not in draws:
            draws[key] = np.zeros((size + 1, keep))
        draws[key] += z[:, :keep] / (
            6 if task in WEAK else 18 if task.startswith("timing") else 1
        )
        rows.append(
            dict(
                seed=seed,
                model=m,
                task=task,
                direction=direction,
                level=level,
                lag=lag,
                sigma=sigma,
                bank=bank,
                n=w.shape[1],
                normal=a.mean(),
                edited=b.mean(),
                gap=b.mean() - a.mean(),
                win=(b > a).mean() if a.size == b.size else np.nan,
                **rec,
            )
        )

    for k in range(6):
        for name in WEAK:
            key = f"{name}_{k}"
            samples = data[key][i] if i is not None else data["ideal" + key]
            for q, level in enumerate(("system", "local")):
                if i is None and (q == 0) != (m == "oracle_mix"):
                    continue
                for label, p in named(samples[:, :, q].astype(float), "weak").items():
                    pair(name, label, level, p, W[samples.shape[1]][k], k)
        if i is None:
            continue
        for bank in range(3):
            t = data[f"t{k}_{bank}"][i].astype(float)
            for q, level in enumerate(("system", "local")):
                for step, task in enumerate(
                    ("timing", "timing_response", "timing_sync")
                ):
                    for name, p in named(t[:, :, q + step * 2], "timing").items():
                        if step and name not in ("both", "hEL", "hLE"):
                            continue
                        pair(task, name, level, p, M[bank], k, bank)
    if i is not None:
        v = data["ctrl"][i].astype(float)
        for task, cells, items in [
            ("ramp", "NJRD", ["D-J", "R-J", "R-N", "D-N", "J-N"]),
            ("shift", "RJ", ["R-J"]),
            ("step", ["normal", "legal_step"], ["legal_step"]),
        ]:
            signs = [1, -1] if task != "step" else [0]
            sets = {c: np.stack([v[INDEX[task, c, s]] for s in signs]) for c in cells}
            for item in items:
                a, b = (
                    (sets["normal"], sets["legal_step"])
                    if task == "step"
                    else (sets[item[-1]], sets[item[0]])
                )
                for q, level in enumerate(("system", "local", "driver")):
                    for label, part in [("both", slice(None))] + (
                        [("positive", 0), ("negative", 1)] if task != "step" else []
                    ):
                        pair(
                            task,
                            item + "_" + label,
                            level,
                            (a[part, ..., q], b[part, ..., q]),
                            U,
                        )
                        rows[-1]["both_up"] = (b[..., q] > a[..., q]).all(0).mean()
                if task == "shift":
                    for sign, x, y in zip(signs, b, a):
                        gap = x[:, 0] - y[:, 0]
                        local = x[:, 1] > y[:, 1]
                        shifts.append(
                            dict(
                                seed=seed,
                                model=m,
                                sign=sign,
                                correct=local.sum(),
                                reversed=((gap < -3e-6) & local).sum(),
                                ties=(abs(gap) <= 3e-6).sum(),
                                system_win=(gap > 3e-6).sum(),
                                system_gap=gap.mean(),
                            )
                        )
    print(seed, m, flush=True)
    return rows, draws, shifts


def aggregate(args, results):
    rows, draws, shifts = zip(*results)
    df = pd.DataFrame([r for part in rows for r in part])
    rev = pd.DataFrame([r for part in shifts for r in part])
    assert rev[(rev.seed == 2025) & (rev.model == "B0")].reversed.sum() == 292
    save("reversal", add_mean(rev, ["model", "sign"]))
    save("strata", df[(df.bank >= 0) | (df.lag > 0)])
    keys = ["model", "task", "direction", "level"]
    grouped = (
        df.drop(columns=["lag", "sigma", "bank"])
        .groupby(["seed", *keys], as_index=False)
        .mean()
    )
    out = add_mean(grouped[grouped.model.isin(ALL)], keys)
    oracles = grouped[~grouped.model.isin(ALL)]
    save("ideal", oracles.drop(columns="seed"))
    lookup = dict(zip(args, draws))
    intervals = []
    for task, name, level in lookup[2025, TF]:
        key = (task, name, level)
        dist = {m: seed_values([lookup[year, m][key] for year in YEARS]) for m in ALL}
        for seed in [*map(str, YEARS), MEAN]:
            for m, b, x in contrasts({k: v[seed] for k, v in dist.items()}):
                rec = dict(
                    seed=seed,
                    task=task,
                    direction=name,
                    level=level,
                    model=m,
                    reference=b,
                    auc=x[0, 0],
                    **interval(x[1:, 0]),
                )
                for j in range(1, x.shape[1]):
                    k = FIELDS[j]
                    rec[k] = x[0, j]
                    rec.update({k + "_" + p: t for p, t in interval(x[1:, j]).items()})
                intervals.append(rec)
    bounds = pd.DataFrame(intervals)
    save("mechanism_delta", bounds[bounds.reference != "self"])
    fields = ["seed", *keys]
    data = out.merge(
        bounds[bounds.reference == "self"][[*fields, "lo", "hi", "auc"]],
        on=fields,
        validate="one_to_one",
        suffixes=("", "_check"),
    )
    assert len(data) == len(out) and (data.auc - data.auc_check).abs().max() < 1e-9
    save("mechanisms", data.drop(columns="auc_check"))
    # One shared statistical signal, no counts for training repetitions.
    unique = data[
        data.model.isin(["W", "W1"]) & (data.seed == "2025") & data.task.isin(WEAK)
    ]
    save("signal", unique.drop(columns="seed"))


if __name__ == "__main__":
    for y in YEARS:
        wait(folder(y) / "controlled.json")
    start = time.monotonic()
    errors = load()
    args = [(y, m) for y in YEARS for m in ALL] + [
        (2025, k) for k in ("oracle_mix", "oracle_local")
    ]
    with mp.get_context("fork").Pool(12) as pool:
        results = pool.map(one, args, chunksize=1)
    aggregate(args, results)
    write(ROOT / "mechanisms.json", dict(v3=errors, seconds=time.monotonic() - start))
    print("done")
