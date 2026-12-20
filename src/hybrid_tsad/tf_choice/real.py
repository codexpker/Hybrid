"""Post-seal public and QUERY evaluation on archive clocks. No model selection."""

import ctypes
from collections import defaultdict
import multiprocessing as mp
import subprocess, time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
from ..lag_masked.fusion_evaluate import events, labels, subset_metrics, RAW
from ..tf_sender.events import contributions
from ..tf_multiscale.stats import rates
from .plan import ROOT, SEEDS, base, read, digest, write, ALL, STATES, C, cfg
from .effects import attributes, estimates

OUT = ROOT / "release"
FIELDS = [
    "AP",
    "ROC_AUC",
    "fpr5",
    "tpr_at",
    "source_fpr",
    "source_tpr",
    "fixed_fpr",
    "fixed_tpr",
    "shared_fpr",
    "shared_tpr",
]
METRICS = FIELDS + ["VUS_PR", "VUS_ROC"]


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(rows)
    big = len(frame) > 6000
    frame.to_csv(
        OUT / (name + (".csv.gz" if big else ".csv")),
        index=False,
        float_format="%.17g",
        compression={"method": "gzip", "compresslevel": 3, "mtime": 0} if big else None,
    )


def compile_kernel(suffix=""):
    global KERNEL, VOLUME
    path = ROOT / ("block" + suffix + ".so")
    subprocess.run(
        [
            "g++",
            "-O3",
            "-fPIC",
            "-shared",
            str(base.SRC / "block.cpp"),
            str(base.SRC / "volume.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )
    KERNEL = ctypes.CDLL(str(path)).blocks
    KERNEL.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
    KERNEL.restype = None
    VOLUME = ctypes.CDLL(str(path)).volumes
    VOLUME.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
    VOLUME.restype = None


def order(w):
    rng = np.random.default_rng(91219103)
    g = np.arange(w.shape[1], dtype="int32")
    return np.stack([g] + [rng.permutation(np.repeat(g, row)) for row in w[1:]])


def volume(y, s, w):
    idx = np.argsort(-s).astype("int32")
    v = s[idx]
    arrays = [
        idx,
        np.r_[v[1:] != v[:-1], True].astype("uint8"),
        y.astype("uint8"),
        w,
        order(w),
        np.empty((len(w), 2)),
    ]
    VOLUME(len(y), w.shape[1], len(w), *[a.ctypes.data for a in arrays])
    return arrays[-1]


def counts(n, seed):
    rng = np.random.default_rng(seed)
    return np.vstack(
        [np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=1000)]
    ).astype("int32")


def blocks(y, s, thresholds):
    w = counts((len(y) + 1023) // 1024, 91219101)
    idx = np.argsort(-s)
    v = s[idx]
    arrays = [
        (idx // 1024).astype("int32"),
        y[idx].astype("uint8"),
        np.r_[v[1:] != v[:-1], True].astype("uint8"),
        (v[:, None] > np.array(thresholds)).astype("uint8"),
        w,
        np.empty((len(w), 10)),
    ]
    KERNEL(len(y), w.shape[1], len(w), *[t.ctypes.data for t in arrays])
    return arrays[-1]


def axis(seed, mode):
    return read(ROOT / f"{mode}_{seed}.json")


def domain(t):
    return "SMD" if t.startswith("machine") else "SKAB" if t.startswith("sk_") else t


def names(mode, d):
    return ALL + cfg()["permuted"] if mode == "public" else ALL


def cutoffs(k, name):
    cuts = read(ROOT / f"scores/{k}/select/done.json")["cuts"]
    if name.startswith("shuffle"):
        return (float("nan"),) * 3
    return cuts[name], cuts[C], cuts["Z0"]


def get_scores(record, keys):
    parts = []
    for path, a, b in record["parts"]:
        d = ROOT / path
        columns = read(d / "done.json")["names"]
        parts.append(
            np.load(d / "scores.npy", mmap_mode="r")[
                a:b, [columns.index(k) for k in keys]
            ].copy()
        )
    return np.concatenate(parts, axis=0).astype(float)


def data(seed, mode, task, keys):
    record = axis(seed, mode)[task]
    lo, hi = record["lo"], record["hi"]
    file = record["file"]
    truth = (
        pd.read_csv(RAW / file, sep=";", usecols=["anomaly"]).anomaly.to_numpy()
        if domain(task) == "SKAB"
        else np.asarray(labels(task))
    ) > 0
    y = truth[lo:hi]
    c = np.r_[0, truth.cumsum()]
    clean = c[lo + 1 : hi + 1] == c[lo - 191 : hi - 191]
    keep = [c for c in keys if c not in cfg()["permuted"]]
    scores = get_scores(record, keep)
    if keep != keys:
        path = ROOT / f"shuffle/{seed}/{task}.npy"
        vals = np.load(path)
        scores = np.column_stack(
            [
                scores,
                *(vals[:, cfg()["permuted"].index(i)] for i in keys if i not in keep),
            ]
        )
    assert len(y) == len(scores) == hi - lo and not (clean & y).any()
    return file, lo, y, clean, scores


def mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def events_table(y, s, cut, base, start, top, high_c):
    ranks = rankdata(s) / len(s)
    n = np.sort(s[~y])
    pct = (np.searchsorted(n, s, "left") + np.searchsorted(n, s, "right")) / (
        2 * len(n)
    )
    part = contributions(y, s)
    intervals = events(y)
    major = max(intervals, key=lambda z: z[1] - z[0])
    hit = s > cut
    onset = np.zeros(len(y), bool)
    recovery = onset.copy()
    rows = []
    for i, j in intervals:
        m = min(i + 32, j)
        p = min(i + 192, j)
        onset[i:m] = True
        stop = j
        while stop < min(j + 192, len(y)) and not y[stop]:
            stop += 1
        recovery[j:stop] = True
        alarm = hit[j:stop]
        periods = events(alarm)
        rows.append(
            dict(
                **base,
                start=start + i,
                end=start + j,
                length=j - i,
                major=(i, j) == major,
                bucket="short" if j - i <= 32 else "medium" if j - i <= 191 else "long",
                rank=mean(ranks[i:j]),
                onset=mean(ranks[i:m]),
                sustain=mean(ranks[m:j]),
                after192=mean(ranks[i + 192 : j]),
                normal_pct=mean(pct[i:j]),
                onset_pct=mean(pct[i:m]),
                sustain_pct=mean(pct[m:j]),
                ap=part[i:j].sum(),
                early=part[i:m].sum(),
                mid=part[m:p].sum(),
                late=part[p:j].sum(),
                hit=mean(hit[i:j]),
                on_hit=mean(hit[i:m]),
                late_hit=mean(hit[i + 192 : j]),
                recovery_n=stop - j,
                recovery=mean(ranks[j:stop]),
                recovery_pct=mean(pct[j:stop]),
                recovery_fpr=mean(alarm),
                alarms=int(alarm.sum()),
                initial=next((int(a) for a in np.flatnonzero(~alarm)), len(alarm)),
                longest=max([b - a for a, b in periods] + [0]),
            )
        )
    phases = [
        dict(
            **base,
            phase=label,
            n=idx.sum(),
            normal_pct=mean(pct[idx]),
            over=mean(hit[idx]),
            ap=part[idx].sum(),
        )
        for label, idx in [
            ("high_Z0", top),
            ("high_C", high_c),
            ("onset", onset),
            ("sustain", y & ~onset),
            ("recovery", recovery),
        ]
    ]
    a, b = major
    keep = np.ones(len(y), bool)
    keep[a:b] = False
    reduced = average_precision_score(y[keep], s[keep]) if y[keep].any() else np.nan
    return rows, phases, reduced


def one(job):
    mode, k, group, todo = job
    d = domain(group[0])
    cols = list(dict.fromkeys(["Z0", C] + todo))
    samples = {t: data(k, mode, t, cols) for t in group}
    result = []
    ev = []
    ph = []
    boots = {}
    # Choose the high-normal subset once, across eligible segments within file.
    valids = [t for t in group if len(np.unique(samples[t][2])) == 2]
    if not valids:
        return result, ev, ph, boots
    normals = np.concatenate(
        [samples[t][4][~samples[t][2], cols.index("Z0")] for t in valids]
    )
    top = np.zeros(len(normals), bool)
    top[np.argsort(-normals, kind="stable")[: int(np.ceil(0.05 * len(top)))]] = True
    offset = 0
    for task in valids:
        file, start, y, clean, matrix = samples[task]
        high = np.zeros(len(y), bool)
        high[~y] = top[offset : offset + (~y).sum()]
        offset += (~y).sum()
        high_c = np.zeros(len(y), bool)
        normal = np.flatnonzero(~y)
        high_c[
            normal[
                np.argsort(-matrix[normal, cols.index(C)], kind="stable")[
                    : int(np.ceil(0.05 * len(normal)))
                ]
            ]
        ] = True
        for col, s in zip(cols, matrix.T):
            if col not in todo:
                continue
            key = dict(panel=mode, seed=k, domain=d, file=file, task=task, model=col)
            cuts = cutoffs(k, col)
            cut = cuts[0]
            scores = subset_metrics(np.arange(len(y)), s, y.astype(int), 0, len(y))
            scores.update(rates(s[~y], s[y], cut))
            for name, th in zip(("fixed", "shared"), cuts[1:]):
                scores[name + "_fpr"] = mean(s[~y] > th)
                scores[name + "_tpr"] = mean(s[y] > th)
            shuffle = col.startswith("shuffle")
            er, profiles, red = events_table(y, s, cut, key, start, high, high_c)
            if shuffle:
                for field in FIELDS[2:]:
                    scores[field] = np.nan
                for item in er:
                    for field in [
                        "hit",
                        "on_hit",
                        "late_hit",
                        "recovery_fpr",
                        "alarms",
                        "initial",
                        "longest",
                    ]:
                        item[field] = np.nan
                for item in profiles:
                    item["over"] = np.nan
            for item in er:
                for field in ("ap", "early", "mid", "late"):
                    item[field] /= len(valids) * (
                        28 if d == "SMD" else 33 if d == "SKAB" else 1
                    )
            ev.extend(er)
            ph.extend(profiles)
            result.append(
                dict(
                    **key,
                    **scores,
                    cut=cut,
                    original_cut=cuts[1],
                    low_cut=cuts[2],
                    clean_fpr=mean(s[clean] > cut) if not shuffle else np.nan,
                    clean_n=int(clean.sum()),
                    without=red,
                )
            )
            if d in ("PSM", "SWAT"):
                draws = np.column_stack(
                    [
                        blocks(y, s, cuts),
                        volume(y, s, counts((len(y) + 1023) // 1024, 91219101)),
                    ]
                )
                if shuffle:
                    draws[:, 2:10] = np.nan
                np.testing.assert_allclose(
                    draws[0], [scores[f] for f in METRICS], atol=1e-11, rtol=0
                )
                boots[mode, k, d, col] = draws
    return result, ev, ph, boots


MEAN = "2026-27"


def combine(df, keys):
    x = df[df.seed.isin([2026, 2027])].groupby(keys, as_index=False, dropna=False)
    assert (x.size()["size"] == 2).all()
    return pd.concat(
        [df, x.mean(numeric_only=True).assign(seed=MEAN)], ignore_index=True
    )


def aggregate(segment, ev, ph, boots):
    fields = METRICS + ["without", "clean_fpr", "cut", "original_cut", "low_cut"]
    keys = ["panel", "domain", "model"]
    g = segment.groupby(["seed", *keys, "file"])
    units = (
        g[fields].mean().join(g[["points", "positives", "clean_n"]].sum()).reset_index()
    )
    g = units.groupby(["seed", *keys])
    totals = (
        g[fields].mean().join(g[["points", "positives", "clean_n"]].sum()).reset_index()
    )
    totals["files"] = g.size().to_numpy()
    sums = ev.groupby(["seed", *keys]).ap.sum()
    np.testing.assert_allclose(sums, totals.AP, atol=1e-10, rtol=0)
    assert (
        ev[(ev.panel == "public") & (ev.model == "Z0")].groupby("seed").size() == 462
    ).all()
    tab = combine(totals, keys)
    save("segment", segment)
    save("units", combine(units, [*keys, "file"]))
    save("events", ev)
    save("phases", ph)
    save("overall", tab)

    for panel, n in [("public", 48), ("query", 24)]:
        a = totals[(totals.panel == panel) & totals.model.isin(STATES)]
        assert len(a) == n
        if panel == "query":
            assert (a.points == a.domain.map({"PSM": 64629, "SMD": 439946})).all()
        save(panel, a)
    save(
        "matrix",
        tab[(tab.panel == "public") & tab.model.isin(STATES) & (tab.seed == MEAN)],
    )
    # Resample files and machines as complete units. Use one set of indices per domain.
    for (mode, k, d, col), group in units.groupby(["panel", "seed", "domain", "model"]):
        if d not in ("SKAB", "SMD"):
            continue
        x = group.sort_values("file")[METRICS].to_numpy()
        n = len(x)
        assert n == (33 if d == "SKAB" else 28)
        boots[mode, k, d, col] = counts(n, 91219102 + (d == "SKAB")) @ x / n
    for k in SEEDS:
        for col in names("public", "SMD"):
            boots["public", k, "focus", col] = (
                boots["public", k, "SKAB", col] + boots["public", k, "SMD", col]
            ) / 2
    for mode, k, d, col in list(boots):
        if k == 2026:
            boots[mode, MEAN, d, col] = (
                boots[mode, 2026, d, col] + boots[mode, 2027, d, col]
            ) / 2
    rows = []
    delta = []
    for mode, k, d in dict.fromkeys(key[:3] for key in boots):
        sub = {
            col: v for (m, t, r, col), v in boots.items() if (m, t, r) == (mode, k, d)
        }
        for i, metric in enumerate(METRICS[: next(iter(sub.values())).shape[1]]):
            v = {c: x[:, i] for c, x in sub.items()}
            v = {n: x for n, x in v.items() if np.isfinite(x[0])}
            common = np.logical_and.reduce([np.isfinite(x) for x in v.values()])
            v = {name: np.where(common, x, np.nan) for name, x in v.items()}
            for c, x in v.items():
                rows.append(
                    dict(
                        panel=mode,
                        seed=k,
                        domain=d,
                        model=c,
                        metric=metric,
                        **estimates(x),
                    )
                )
            delta.extend(
                attributes(
                    v,
                    d,
                    k,
                    metric,
                    mode,
                    cut="Z0"
                    if metric.startswith("shared")
                    else "C"
                    if metric.startswith("fixed")
                    else "own",
                )
            )
    save("real_interval", rows)
    save("real_effect", delta)


def gate():
    doc = read(ROOT / "sealed.json")
    assert doc["trained"] == digest(ROOT / "trained.json")
    assert doc["raw"] == digest(ROOT / "raw.json")
    for k, rows in doc["shuffle"].items():
        for r in rows:
            assert r["sha"] == digest(ROOT / f"shuffle/{k}/{r['name']}.npy")
    assert doc["lock"] == digest(ROOT / "lock.json")
    for k, h in doc["cache"].items():
        assert digest(ROOT / f"cache/{k}/done.json") == h
    raw = read(ROOT / "raw.json")
    for token, h in raw["axes"].items():
        assert digest(ROOT / (token + ".json")) == h
    assert len(raw["entries"]) == 978
    for r in raw["entries"]:
        folder = ROOT / r["path"]
        assert digest(folder / "done.json") == r["receipt"]
        assert (
            digest(
                folder / ("bank.npz" if folder.name == "controlled" else "scores.npy")
            )
            == r["sha"]
        )
    for r in read(ROOT / "trained.json"):
        d = ROOT / r["run"]
        assert digest(d / "final.pt") == r["sha"] and read(d / "done.json") == r
    return digest(ROOT / "sealed.json")


def run():
    seal = gate()
    start = time.time()
    compile_kernel()
    jobs = []
    for mode in ("public", "query"):
        for k in SEEDS:
            files = defaultdict(list)
            for name, r in axis(k, mode).items():
                files[r["file"]].append(name)
            for group in files.values():
                d = domain(group[0])
                v = names(mode, d)
                width = 3 if d in ("SWAT", "PSM") else len(v)
                jobs.extend(
                    [
                        (mode, k, group, v[j : j + width])
                        for j in range(0, len(v), width)
                    ]
                )
    jobs.sort(
        key=lambda j: -sum(
            axis(j[1], j[0])[t]["hi"] - axis(j[1], j[0])[t]["lo"] for t in j[2]
        )
    )
    rows = []
    ev = []
    ph = []
    boots = {}
    with mp.get_context("fork").Pool(32) as pool:
        for i, (r, e, h, b) in enumerate(pool.imap_unordered(one, jobs)):
            if i % 10 == 0:
                print(i, len(jobs), time.time() - start, flush=True)
            rows.extend(r)
            ev.extend(e)
            ph.extend(h)
            boots.update(b)

    def sorted_df(x):
        return pd.DataFrame(x).sort_values(
            ["panel", "seed", "domain", "file", "task", "model"], kind="stable"
        )

    aggregate(sorted_df(rows), sorted_df(ev), sorted_df(ph), boots)
    write(
        OUT / "real.json",
        dict(
            seal=seal,
            start=start,
            seconds=time.time() - start,
            files=len(jobs),
            segments=len(rows),
            events=len(ev),
        ),
    )


if __name__ == "__main__":
    run()
