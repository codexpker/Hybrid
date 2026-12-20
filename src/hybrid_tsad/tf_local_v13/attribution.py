"""Post-seal two-order decomposition, paired ranking bounds and stage bootstrap."""

import ctypes
import multiprocessing as mp
import subprocess
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..tf_sender.events import contributions
from .effects import attributes, estimates
from .plan import (
    EXTRA,
    OUT,
    ROOT,
    SEEDS,
    SRC,
    STATES,
    C,
    F,
    T,
    V,
    cfg,
    digest,
    read,
    v12,
    write,
)
from .real import MEAN, axis, counts, cutoffs, data, domain, events, gate, save

ARMS = [F, V, C, "Z0", *STATES, "permute", "half", "Fixed.11"]
KEYS = ARMS + ["off", *EXTRA]
MET = ["early", "mid", "late", "recovery_fpr"]


def stages(y):
    s = np.zeros_like(y, dtype=np.uint8)
    for i, j in events(y):
        s[i : min(i + 32, j)] = 1
        s[i + 32 : min(i + 192, j)] = 2
        s[i + 192 : j] = 3
        end = j
        while end < min(j + 192, len(y)) and not y[end]:
            end += 1
        s[j:end] = 4
    assert np.array_equal(y, (s > 0) & (s < 4))
    return s


def phase(y, z, s, cut, long):
    a = contributions(y, z)
    g = [a[s == j].sum() for j in (1, 2, 3)]
    alarm = z > cut
    rec = alarm[s == 4].mean() if (s == 4).any() else np.nan
    ref = np.array(g + [rec])
    if not long:
        return ref
    ix = np.argsort(-z)
    score = z[ix]
    w = counts((len(y) + 1023) // 1024, 91219101)
    arr = [
        (ix // 1024).astype("int32"),
        s[ix],
        np.r_[score[1:] != score[:-1], True].astype("uint8"),
        alarm[ix].astype("uint8"),
        w,
        np.empty((len(w), 4)),
    ]
    kernel(len(y), w.shape[1], len(w), *[a.ctypes.data for a in arr])
    np.testing.assert_allclose(arr[-1][0], ref, atol=1e-10, rtol=0)
    return arr[-1]


def split(y, s, base, new, **tags):
    def calc(z):
        a = contributions(y, z)
        return np.array([a.sum(), a[s == 3].sum()])

    A = calc(base)
    B = calc(np.where(y, new, base))
    H = calc(np.where(y, base, new))
    D = calc(new)
    fault = (B - A + D - H) / 2
    normal = (H - A + D - B) / 2
    np.testing.assert_allclose(fault + normal, D - A, rtol=0, atol=1e-12)
    return [
        dict(
            **tags,
            metric=label,
            A00=A[j],
            A10=B[j],
            A01=H[j],
            A11=D[j],
            fault=fault[j],
            normal=normal[j],
            change=D[j] - A[j],
        )
        for j, label in enumerate(["AP", "late"])
    ]


def ranking(y, x, b, ordinal, meta):
    order = cfg()["pair_sampling"]
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    size = len(pos) * len(neg)
    if size > order["cap"]:
        g = np.random.default_rng(np.random.SeedSequence([order["seed"], ordinal]))
        a = g.choice(pos, size=order["cap"])
        n = g.choice(neg, size=order["cap"])
    else:
        a = np.repeat(pos, len(neg))
        n = np.tile(neg, len(pos))
    f = x[F][a] - x[F][n]
    good = f > 0
    bad = f < 0
    large = np.abs(f) > 2 * b
    rows = []
    for name in STATES:
        z = x[name][a] - x[name][n]
        assert not ((z * f <= 0) & large).any()

        def num(v):
            return int(v.sum())

        rows.append(
            dict(
                **meta,
                model=name,
                n=len(a),
                population=size,
                ordinal=ordinal,
                correct=num(good),
                wrong=num(bad),
                tie=num(f == 0),
                large_correct=num(good & large),
                large_wrong=num(bad & large),
                preserved=num(good & (z > 0)),
                reversed=num(good & (z < 0)),
                corrected=num(bad & (z > 0)),
                new_tie=num(z == 0),
            )
        )
    return rows


def real(job):
    k, ordinal, name = job
    file, _, y, clean, z = data(k, "public", name, KEYS)
    x = dict(zip(KEYS, z.T))
    assert np.array_equal(x[F], x["off"])
    b = read(ROOT / f"cache/{k}/done.json")["b"]
    for n in STATES:
        assert np.max(abs(x[n] - x[F])) <= b + 2e-5
    meta = dict(seed=k, domain=domain(name), task=name, file=file)
    quality = dict(**meta, n=len(y), skip=x["skip"].mean(), support=x["support"].mean())
    if y.all() or not y.any():
        return quality, [], [], [], {}
    s = stages(y)
    neg = np.flatnonzero(~y)
    high = np.zeros_like(y)
    high[
        neg[np.argsort(-x[F][neg], kind="stable")[: int(np.ceil(len(neg) * 0.05))]]
    ] = True
    groups = {
        "normal": ~y,
        "ordinary": (~y) & (~high) & (s != 4),
        "high_F": high,
        "clean": clean,
        "fault": y,
        "onset": s == 1,
        "middle": s == 2,
        "late": s == 3,
        "recovery": s == 4,
    }
    diag = []
    parts = []
    draws = {}
    for model in ARMS:
        cut = cutoffs(k, model)[0]
        draws[model] = phase(y, x[model], s, cut, domain(name) in ["PSM", "SWAT"])
        if model in [F, V, T, *STATES]:
            rank = rankdata(x[model]) / len(y)
            for key, mask in groups.items():
                if not mask.any():
                    continue
                a = x[model][mask]
                info = dict(
                    **meta,
                    phase=key,
                    model=model,
                    n=len(a),
                    score=a.mean(),
                    rank=rank[mask].mean(),
                    alarm=(a > cut).mean(),
                )
                for col, u in dict(
                    delta=a - x[F][mask], **{q: x[q][mask] for q in EXTRA if model == T}
                ).items():
                    info[col] = u.mean()
                    info[col + "_sd"] = u.std()
                    info[col + "_05"], info[col + "_50"], info[col + "_95"] = (
                        np.quantile(u, [0.05, 0.5, 0.95])
                    )
                diag.append(info)
    for model in (V, T):
        for setting in ("fit", "raw"):
            a, c = [
                x[m] - (centers[k][m] if setting == "fit" else 0) for m in [F, model]
            ]
            if setting == "fit":
                for m, u in [(F, a), (model, c)]:
                    assert np.array_equal(rankdata(x[m]), rankdata(u))
            parts.extend(split(y, s, a, c, **meta, model=model, scale=setting))
    return quality, ranking(y, x, b, ordinal, meta), diag, parts, draws


def bootstrap(reports):
    groups = defaultdict(list)
    for q, _, _, _, draws in reports:
        if draws:
            for m, v in draws.items():
                groups[q["seed"], q["domain"], m, q["file"]].append(v)
    by = defaultdict(dict)
    for (k, d, m, f), samples in groups.items():
        by[k, d, m][f] = (
            pd.DataFrame(samples).mean().values if d in ("SMD", "SKAB") else samples[0]
        )
    draws = {}
    for (k, d, m), fs in by.items():
        if d in ("PSM", "SWAT"):
            draws[k, d, m] = next(iter(fs.values()))
        else:
            vals = np.stack([fs[f] for f in sorted(fs)])
            w = counts(len(vals), 91219102 + (d == "SKAB"))
            den = w @ np.isfinite(vals).astype(float)
            draws[k, d, m] = (w @ np.nan_to_num(vals)) / np.where(den > 0, den, np.nan)
    for k in SEEDS:
        for m in ARMS:
            draws[k, "focus", m] = (draws[k, "SMD", m] + draws[k, "SKAB", m]) / 2
    rows = []
    effects = []
    for d in ("PSM", "SWAT", "SMD", "SKAB", "focus"):
        for k in [*SEEDS, MEAN]:
            for i, metric in enumerate(MET):
                u = {
                    m: (
                        draws[k, d, m]
                        if k != MEAN
                        else (draws[2026, d, m] + draws[2027, d, m]) / 2
                    )[:, i]
                    for m in ARMS
                }
                rows.extend(
                    dict(seed=k, domain=d, model=m, metric=metric, **estimates(x))
                    for m, x in u.items()
                )
                effects.extend(attributes(u, d, k, metric, "public", "stage"))
    save("stage_interval", rows)
    save("stage_effect", effects)


def fit(k):
    import torch

    from ..tf_choice.model import center, load, score

    g = load(k, V)
    m = center(k)
    p = v12.ROOT / f"cache/{k}/data.pt"
    assert digest(p) == read(p.parent / "done.json")["sha"]
    old = torch.load(p, map_location="cuda", weights_only=True)
    rows = []
    with torch.no_grad():
        for i, (a, z, _) in enumerate(old):
            if i % 5 < 2:
                y = score(
                    a,
                    m,
                    g(z).sigmoid(),
                    torch.ones(len(a), dtype=torch.bool, device=a.device),
                )
                rows.append(torch.stack([a[::3, 0], y[::3]], 1))
    z = torch.cat(rows).double().cpu().numpy()
    assert z.shape == (1920, 2)
    return {
        F: float(np.median(z[:, 0])),
        V: float(np.median(z[:, 1])),
        T: read(ROOT / f"jobs/{k}/{T}/done.json")["median"],
    }


def run():
    global centers, kernel
    start = time.time()
    stamp = gate()
    path = ROOT / "stage.so"
    subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", str(SRC / "stage.cpp"), "-o", str(path)],
        check=True,
    )
    kernel = ctypes.CDLL(str(path)).phase
    kernel.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
    kernel.restype = None
    centers = {k: fit(k) for k in SEEDS}
    jobs = [(k, i, n) for k in SEEDS for i, n in enumerate(axis(k, "public"))]
    with mp.get_context("fork").Pool(12) as pool:
        reports = pool.map(real, jobs, chunksize=1)
    for i, key in enumerate(
        ["support", "real_pairs", "phase_distribution", "replacement"]
    ):
        save(key, [a for r in reports for a in ([r[i]] if i == 0 else r[i])])
    bootstrap(reports)
    write(
        OUT / "attribution.json",
        dict(seal=stamp, start=start, seconds=time.time() - start, centers=centers),
    )


if __name__ == "__main__":
    run()
