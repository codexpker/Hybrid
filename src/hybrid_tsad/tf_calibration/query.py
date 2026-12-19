"""Evaluate only after 3 complete seals. Paired resampling matches V7."""

import time
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as ap
from ..lag_masked.fusion_evaluate import events, labels, subset_metrics
from ..tf_multiscale.measure import block_ap, contributions, rates
from ..tf_mixed.common import ROOT as V7, folder, byseed, interval
from ..tf_pool.common import write
from .core import ROOT, YEARS, CFG, ARMS, U, MEAN, avg, path, save, read
from .replay import validate


def compute(job):
    t, y = job
    info = LOCK["devices"][t]
    a, b, d = info["start"], info["end"], info["domain"]
    truth = np.asarray(labels(t)) > 0
    cs = np.r_[0, truth.cumsum()]
    clean = cs[a + 1 : b + 1] == cs[a - 191 : b - 191]
    h = truth[a:b]
    assert len(h) == b - a and not (h & clean).any()
    axis = events(h)
    major = max(axis, key=lambda pair: pair[1] - pair[0])
    cut = read(path(y) / "maps.json")["records"][t]["cut"]
    cut["V7-U"] = read(folder(y) / "weights.json")["fits"][d + "-U"]["cut"]
    x = dict(np.load(path(y) / (t + ".npz")))
    key = dict(seed=y, domain=d, file=t)
    scores = dict((k, ap(h, v)) for k, v in x.items())
    assert scores["mono"] == scores["Z"]
    rec, ev, big = [], [], []
    for k in [*ARMS, "V7-U"]:
        s = x[k]
        base = dict(**key, arm=k)
        r = subset_metrics(np.arange(len(s)), s, h.astype(int), 0, len(s))
        assert abs(scores[k] - r["AP"]) < 1e-11
        th = cut[k]
        u = dict(
            **base,
            **r,
            **rates(s[~h], s[h], th),
            source_cut=th,
            empirical_cut=np.sort(s[~h])[-1 - (~h).sum() // 20],
            empirical_clean=(s[clean] > np.sort(s[~h])[-1 - (~h).sum() // 20]).mean()
            if clean.any()
            else np.nan,
            clean_n=clean.sum(),
            clean_fpr=(s[clean] > th).mean() if clean.any() else np.nan,
        )
        if k in ("Z", U):
            q = cut[k + "_support"]
            u.update(
                support_cut=q,
                support_fpr=(s[~h] > q).mean(),
                support_tpr=(s[h] > q).mean(),
                support_clean=(s[clean] > q).mean() if clean.any() else np.nan,
            )
        rec.append(u)
        ranks = rankdata(s) / len(s)
        part = contributions(h, s)
        assert abs(part.sum() - r["AP"]) < 1e-11
        for i, j in axis:
            m, n = min(i + 32, j), min(i + 191, j)
            normal = ~h[j : j + 192]
            recov = ranks[j : j + 192][normal]
            ev.append(
                dict(
                    **base,
                    start=a + i,
                    end=a + j,
                    length=j - i,
                    major=(i, j) == major,
                    rank=ranks[i:j].mean(),
                    onset=ranks[i:m].mean(),
                    sustain=ranks[m:j].mean() if m < j else np.nan,
                    ap=part[i:j].sum(),
                    early=part[i:m].sum(),
                    mid=part[m:n].sum(),
                    late=part[n:j].sum(),
                    hit=(s[i:j] > th).mean(),
                    on_hit=(s[i:m] > th).mean(),
                    recovery=recov.mean() if len(recov) else np.nan,
                    recovery_fpr=(s[j : j + 192][normal] > th).mean()
                    if len(recov)
                    else np.nan,
                )
            )
        if d == "PSM":
            i, j = major
            keep = np.ones(len(s), bool)
            keep[i:j] = False
            big.append(
                dict(
                    **base,
                    start=i + a,
                    end=j + a,
                    without=ap(h[keep], s[keep]),
                    major_ap=part[i:j].sum(),
                    other_ap=part[keep].sum(),
                    onset=ranks[i : i + 32].mean(),
                    sustain=ranks[i + 32 : j].mean(),
                )
            )
    return rec, ev, big, dict(**key, **scores)


def boot(job):
    y, k = job
    t = LOCK["devices"]["PSM"]
    return block_ap(
        np.asarray(labels("PSM"))[t["start"] : t["end"]] > 0,
        np.load(path(y) / "PSM.npz")[k],
        W,
    )


def contrasts(m):
    out = {
        k + " - " + b: m[k] - m[b]
        for k, b in [
            (U, "Z"),
            (U, "S-local"),
            ("U-pool", "S-pool"),
            (U, "U-pool"),
            ("S-local", "S-pool"),
            ("S-local", "Z"),
            ("S-pool", "Z"),
            ("U-pool", "Z"),
            (U, "resetR"),
            (U, "resetC"),
            ("V7-U", "Z"),
            ("R", "Z"),
            ("C", "Z"),
        ]
    }
    out["net"] = out["U-local - U-pool"] - out["S-local - S-pool"]
    return out


def compare(data, blocks):
    rows = []
    smd = data[data.domain == "SMD"].copy()
    for k, v in contrasts(smd).items():
        smd[k] = v
    plus = smd[(smd.seed == MEAN) & (smd.R > smd.Z)].file
    assert len(plus) == 20
    smd["R_above_Z"] = smd.file.isin(plus)
    save("devices", smd)
    sub = []
    for (y, g), v in smd.groupby(["seed", "R_above_Z"]):
        for k, a in contrasts(v).items():
            sub.append(
                dict(
                    seed=y,
                    R_above_Z=g,
                    contrast=k,
                    n=len(a),
                    delta=a.mean(),
                    wins=(a > 0).sum(),
                    losses=(a < 0).sum(),
                    median=a.median(),
                    worst=a.min(),
                    device=v.loc[a.idxmin(), "file"],
                )
            )
    save("groups", sub)
    for y in [*map(str, YEARS), MEAN]:
        v = smd[smd.seed == y].sort_values("file").set_index("file")
        p = data[(data.seed == y) & (data.domain == "PSM")]
        bb = contrasts(
            {
                k: byseed([blocks[i, k] for i in YEARS])[y]
                for k in [*ARMS, *CFG["attribution"]]
            }
        )
        for k, a in contrasts(v).items():
            u = contrasts(p)[k].item()
            z = a.to_numpy()[DRAW].mean(axis=1)
            rows.append(
                dict(
                    seed=y,
                    domain="SMD",
                    contrast=k,
                    AP=a.mean(),
                    **interval(z),
                    wins=(a > 0).sum(),
                    ties=(a == 0).sum(),
                    losses=(a < 0).sum(),
                    median=a.median(),
                    without37=a.drop("machine-3-7").mean(),
                    worst=a.min(),
                    device=a.idxmin(),
                )
            )
            rows.append(dict(seed=y, domain="PSM", contrast=k, AP=u, **interval(bb[k])))
            rows.append(
                dict(
                    seed=y,
                    domain="equal",
                    contrast=k,
                    AP=(u + a.mean()) / 2,
                    **interval((bb[k] + z) / 2),
                )
            )
    save("paired", rows)


if __name__ == "__main__":
    start = time.monotonic()
    validate()
    LOCK = read(ROOT / "lock.json")
    rng = np.random.default_rng(CFG["boot"])
    DRAW = rng.integers(28, size=(1000, 28))
    rng.integers(33, size=(1000, 33))
    n = (CFG["query"]["PSM"] + 1023) // 1024
    W = rng.multinomial(n, np.full(n, 1 / n), size=1000)
    jobs = [(y, k) for y in YEARS for k in [*ARMS, *CFG["attribution"]]]
    with mp.get_context("fork").Pool(12) as pool:
        raw, ev, big, data = zip(
            *pool.map(
                compute, [(t, y) for t in LOCK["devices"] for y in YEARS], chunksize=1
            )
        )
        blocks = dict(zip(jobs, pool.map(boot, jobs, chunksize=1)))
    key = ["domain", "file", "arm"]

    def frame(a):
        return [r for batch in a for r in batch]

    units = avg(frame(raw), key)
    save("units", units)
    save(
        "main",
        units.groupby(["seed", "domain", "arm"], as_index=False).mean(
            numeric_only=True
        ),
    )
    save("longest", avg(frame(big), key))
    e = avg(frame(ev), [*key, "start", "end", "length", "major"])
    save("events", e)
    e["bucket"] = pd.cut(
        e.length, [0, 32, 191, np.inf], labels=["short", "medium", "long"]
    )
    h = e.groupby(
        ["seed", "domain", "arm", "bucket"], observed=True, as_index=False
    ).agg(
        n=("length", "size"),
        onset=("onset", "mean"),
        sustain=("sustain", "mean"),
        recovery=("recovery", "mean"),
        fpr=("recovery_fpr", "mean"),
        ap=("ap", "sum"),
        early=("early", "sum"),
        mid=("mid", "sum"),
        late=("late", "sum"),
    )
    h.loc[h.domain == "SMD", ["ap", "early", "mid", "late"]] /= 28
    save("phases", h)
    data = avg(data, ["domain", "file"])
    save("attribution", data)
    save(
        "ablation",
        data.groupby(["seed", "domain"], as_index=False).mean(numeric_only=True),
    )
    old = pd.read_csv(V7 / "release/attribution.csv", dtype={"seed": str}).set_index(
        ["seed", "task", "arm"]
    )
    for r in data.to_dict("records"):
        for k, b in [("Z", "Z"), ("V7-U", "U"), ("R", "OJ")]:
            assert abs(r[k] - old.at[(r["seed"], r["file"], b), "AP"]) < 1e-11
    compare(data, blocks)
    write(ROOT / "query.json", dict(seconds=time.monotonic() - start))
    print("measured")
