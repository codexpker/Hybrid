"""Whole-background resampling with shared identity across directions and seeds."""

import ctypes, subprocess, multiprocessing as mp
import numpy as np
import pandas as pd
from .plan import ROOT, SRC, PRE, SEEDS, real, MAIN
from .model import VAR, FULL, PROBES
from .common import save, start, finish, ci, thresholds, combine
from ..tf_frozen_1220.paired import avg

MET = "auc cross win tie fpr tpr source_fpr source_tpr".split()
TAGS = ["eight", "six", "twelve", "ramp"]
THREE = ["PSM", "SWAT", "SMD"]


def prepare():
    global LIB
    so = ROOT / "triples.so"
    subprocess.run(
        ["g++", "-O3", "-fPIC", "-shared", str(SRC / "triples.cpp"), "-o", str(so)],
        check=True,
    )
    LIB = ctypes.CDLL(str(so)).triples
    LIB.argtypes = (
        [ctypes.c_int] * 2 + [ctypes.c_void_p] * 2 + [ctypes.c_double, ctypes.c_void_p]
    )
    LIB.restype = None
    # Include repeated IDs, ties and a degenerate draw.
    a = np.array([[1.0, 2, 1], [2, 1, 3], [1, 2, 0]])
    w = np.array([[3, 1, 1], [2, 2, 0], [3, 0, 0]], dtype="i")
    for r, m in zip(triples(a, w, 1), w):
        b = np.repeat(np.arange(3), m)
        x = a[b, 1:, None]
        y = a[b, 0]
        cells = (x > y) + 0.5 * (x == y)
        ix = np.broadcast_to(b[:, None, None] != b, cells.shape)
        np.testing.assert_allclose(
            r[:2], [cells.mean(), cells[ix].mean() if ix.any() else np.nan]
        )
        assert np.isnan(r[4:6]).all()


def triples(x, w, cut):
    a = np.ascontiguousarray(x, dtype="d")
    b = np.ascontiguousarray(w, dtype=np.int32)
    assert a.shape == (b.shape[1], 3) and np.isfinite(a).all()
    out = np.empty((len(w), 8))
    LIB(len(x), len(b), a.ctypes.data, b.ctypes.data, cut, out.ctypes.data)
    return out


def fetch(t):
    meta = np.load(PRE / "inputs.npz")["m" + t]
    meta = meta[meta[:, 8] >= 0]
    a = np.load(ROOT / f"edits/2025/{t}.shared.npz")
    scores = {k: np.load(ROOT / f"edits/{k}/{t}.npz")["scores"] for k in SEEDS}
    return meta, a, scores


def masks(t, m):
    r = real.axis(2025, "public")[t]
    y = (
        pd.read_csv(
            real.RAW / r["file"], sep=";", usecols=["anomaly"]
        ).anomaly.to_numpy()
        if t.startswith("sk_")
        else np.asarray(real.labels(t))
    ) > 0
    end = m[:, 0].astype(int)
    cum = np.r_[0, y.cumsum()]
    return dict(mixed=np.ones(len(m), bool), normal=cum[end + 1] == cum[end - 191])


def channels(m, a, s):
    w = a["w"]
    for i, n in enumerate(VAR + PROBES):
        yield "shared", n, w[:, :, i]
    yield "shared", "raw64", a["raw64"]
    local = a["loc"][np.arange(len(m)), :, m[:, 8].astype(int)]
    for i, n in enumerate(VAR):
        yield "shared", "local." + n, local[:, :, i]
    for k in SEEDS:
        for i, n in enumerate(FULL):
            yield str(k), n, s[k][:, :, i]


def one(t):
    r = real.axis(2025, "public")[t]
    d = real.domain(t)
    m, a, s = fetch(t)
    clean = masks(t, m)
    single = d in THREE[:2]
    if single:
        first = r["lo"] - 420
        block = ((m[:, 0] - first) // 1024).astype(int)
        draw = real.counts((r["hi"] - first + 1023) // 1024, 91219101)[:, block]
    else:
        draw = np.ones((1, len(m)), dtype="i")
    rows = []
    boot = {}
    counts = []
    cuts = {str(k): thresholds(k) for k in SEEDS}
    inputs = list(channels(m, a, s))
    for subset, group in clean.items():
        for j, tag in enumerate(TAGS):
            g = group & a["mask"][:, j]
            key = dict(domain=d, file=r["file"], record=t, subset=subset, profile=tag)
            counts.append(dict(**key, total=int(group.sum()), used=int(g.sum())))
            if not g.any():
                continue
            for label, idx in [(tag, j)] + ([(tag + "_matched8", 0)] if j else []):
                key["profile"] = label
                w = np.ascontiguousarray(draw[:, g])
                result = {}
                for seed, name, x in inputs:
                    if name == "raw64" and j:
                        continue
                    cut = cuts.get(seed, cuts["2025"])[
                        name.removeprefix("local.") if name != "raw64" else "g64"
                    ]
                    vals = x[g][:, [0, 1 + idx * 2, 2 + idx * 2]]
                    mat = triples(vals, w, cut)
                    if seed != "2025":
                        result.setdefault(name, []).append(mat)
                    for sign, z in [
                        ("both", mat[0]),
                        ("positive", triples(vals[:, [0, 1, 1]], w[:1], cut)[0]),
                        ("negative", triples(vals[:, [0, 2, 2]], w[:1], cut)[0]),
                    ]:
                        if len(vals) > 1:
                            assert (
                                abs((len(vals) * z[0] - z[2]) / (len(vals) - 1) - z[1])
                                < 1e-11
                            )
                        rows.append(
                            dict(
                                **key,
                                seed=seed,
                                model=name,
                                direction=sign,
                                n=len(vals),
                                **dict(zip(MET, z)),
                            )
                        )
                boot[subset, label] = {n: np.mean(z, axis=0) for n, z in result.items()}
    return rows, counts, boot


def run():
    rec = start("weak")
    prepare()
    axis = real.axis(2025, "public")
    rows = []
    cover = []
    parts = {}
    with mp.get_context("fork").Pool(10) as pool:
        for t, (x, c, b) in zip(axis, pool.imap(one, axis)):
            rows.extend(x)
            cover.extend(c)
            parts[t] = b
    save("coverage", cover)
    keys = ["domain", "subset", "profile", "model", "direction"]
    df = combine(pd.DataFrame(rows), keys + ["file", "record"], MET + ["n"])
    save("weak_records", df)
    byfile = df.groupby(keys + ["seed", "file"], as_index=False)[MET].mean()
    save("weak_files", byfile)
    g = byfile.groupby(keys + ["seed"], as_index=False)
    domain = (
        g[MET]
        .mean()
        .merge(
            g.agg(
                files=("file", "size"),
                cross_files=("cross", "count"),
                at5=("tpr", "count"),
            )
        )
    )
    groups = domain[domain.domain.isin(THREE)].groupby(
        keys[1:] + ["seed"], as_index=False
    )
    eq = groups[MET].mean().assign(domain="three")
    main = save("weak_summary", pd.concat([domain, eq], ignore_index=True))
    eff = []
    for subset, label in parts["PSM"]:
        data = {}
        for d in THREE + ["SKAB"]:
            if d in THREE[:2]:
                bag = parts[d][subset, label]
            else:
                names = sorted(
                    {v["file"] for t, v in axis.items() if real.domain(t) == d}
                )
                w = real.counts(len(names), 91219102 + (d == "SKAB"))
                bag = {}
                for key in parts["PSM"][subset, label]:
                    filevals = []
                    for f in names:
                        vals = [
                            parts[t][subset, label][key][0]
                            for t, r in axis.items()
                            if r["file"] == f and (subset, label) in parts[t]
                        ]
                        filevals.append(
                            avg(np.stack(vals)) if vals else np.full(len(MET), np.nan)
                        )
                    v = np.stack(filevals)
                    n = w @ np.isfinite(v).astype(float)
                    bag[key] = (w @ np.nan_to_num(v)) / np.where(n, n, np.nan)
            data[d] = bag
        data["three"] = {
            k: np.mean([data[d][k] for d in THREE], 0) for k in data["PSM"]
        }
        for d, bag in data.items():
            ci(bag, MET, dict(domain=d, subset=subset, profile=label), eff)
            use = main[
                (main.subset == subset)
                & (main.profile == label)
                & (main.domain == d)
                & (main.direction == "both")
                & main.seed.isin([MAIN, "shared"])
            ].set_index("model")
            for k, x in bag.items():
                np.testing.assert_allclose(
                    use.loc[k, MET].to_numpy(float), x[0], atol=1e-12
                )
    save("weak_interval", eff)
    finish(rec)


if __name__ == "__main__":
    run()
