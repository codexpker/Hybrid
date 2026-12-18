"""Label join only after all three score seals. Original coordinates and tie groups."""

import time
import multiprocessing as mp
import pandas as pd
import numpy as np
from scipy.stats import rankdata, kendalltau
from sklearn.metrics import average_precision_score
from ..lag_masked.fusion_evaluate import RAW, events, labels, subset_metrics
from ..tf_multiscale.measure import block_ap, contributions, rates
from ..tf_pool.measure import strikes
from ..tf_pool.common import ROOT as V6, write
from ..conditional_response.campaign import wait
from .common import (
    ROOT,
    DOM,
    CFG,
    folder,
    YEARS,
    ARMS,
    read,
    digest,
    save,
    interval,
    byseed,
    MEAN,
)

Q = ["Z", "S", "S-extra", "U"]
DIAG = ["Eo", "Ej", "OJ", "resetOwn", "resetJoint"]
PAIRS = [("U", "S"), ("U", "S-extra"), ("U", "Z"), ("S", "Z"), ("S-extra", "S")]


def load():
    panel = {}
    for y in YEARS:
        p = folder(y)
        seal = read(p / "sealed.json")
        assert seal["parameters"] == digest(p / "weights.json")
        for t, v in seal["tasks"].items():
            file = p / "scores" / (t + ".npz")
            assert digest(file) == v["sha"]
            a, b = v["start"], v["end"]
            d = v["domain"]
            if t not in panel:
                all_y = (
                    np.asarray(
                        pd.read_csv(RAW / v["file"], sep=";").anomaly
                        if d == "SKAB"
                        else labels(t)
                    )
                    > 0
                )
                truth = all_y[a:b]
                assert len(truth) == b - a and a >= 191
                cs = np.r_[0, all_y.cumsum()]
                clean = cs[a + 1 : b + 1] == cs[a - 191 : b - 191]
                assert not (clean & truth).any()
                panel[t] = dict(
                    truth=truth, clean=clean, start=a, domain=d, file=v["file"]
                )
            r = panel[t]
            assert (r["start"], len(r["truth"]), r["file"]) == (a, b - a, v["file"])
            r[y] = dict(np.load(file))
    rng = np.random.default_rng(CFG["pairs"])
    for t, r in sorted(panel.items()):
        if r["domain"] in DOM:
            a, b = [np.flatnonzero(x) for x in (r["truth"], ~r["truth"])]
            n = len(a) * len(b)
            ids = rng.choice(n, min(10000, n), replace=False)
            r["pair"] = a[ids // len(b)], b[ids % len(b)]
    for d, n in CFG["query"].items():
        assert sum(len(v["truth"]) for v in panel.values() if v["domain"] == d) == n
    return {t: v for t, v in panel.items() if v["truth"].min() != v["truth"].max()}


def geometry(r, seed):
    i, j = r["pair"]
    x = r[seed]["x"]
    z, o, h = (x[i] - x[j]).T
    u = r[seed]["U"]
    margin = u[i] - u[j]
    best = np.maximum.reduce(
        [z + (a - 1) * o + (b - 1) * h for a in (0, 4) for b in (0, 4)]
    )
    bad = z <= 0
    possible = bad & (best > 0)
    fixed = bad & (margin > 0)
    lost = ~bad & (margin <= 0)
    assert not (fixed & ~possible).any()
    counts = dict(
        total=len(i),
        bad=bad.sum(),
        possible=possible.sum(),
        fixed=fixed.sum(),
        lost=lost.sum(),
    )
    return dict(
        **counts,
        impossible_rate=(bad.sum() - possible.sum()) / bad.sum(),
        possible_rate=possible.sum() / bad.sum(),
        fixed_rate=fixed.sum() / bad.sum(),
        lost_rate=lost.sum() / (~bad).sum(),
        net=(fixed.sum() - lost.sum()) / len(i),
        corr=np.corrcoef(x[:, 1:].T)[0, 1],
        mean_abs_change=np.mean(abs(u - x[:, 0])),
        shift=np.mean(u - x[:, 0]),
        tau=kendalltau(u, x[:, 0]).statistic,
    )


def compute(job):
    t, seed = job
    r = TASKS[t]
    y = r["truth"]
    clean = r["clean"]
    d = r["domain"]
    start = r["start"]
    vals = r[seed]
    arms = Q if d in DOM else ARMS
    key = dict(seed=str(seed), domain=d, file=r["file"], task=t)
    geo = dict(**key, **geometry(r, seed)) if d in DOM else None
    records = []
    ev = []
    longest = []
    diag = []
    c = CUTS[seed]
    if d in DOM:
        for m in DIAG + ["Z", "U"]:
            diag.append(dict(**key, arm=m, AP=average_precision_score(y, vals[m])))
    axis = events(y)
    major = max(axis, key=lambda p: p[1] - p[0])
    for m in arms:
        cut = c[d + "-U" if m == "U" else m]["cut"]
        zcut = c["Z"]["cut"]
        s = vals[m]
        ranks = rankdata(s) / len(s)
        checks = subset_metrics(np.arange(len(s)), s, y.astype(int), 0, len(s))
        item = dict(**key, arm=m)
        records.append(
            dict(
                **item,
                **checks,
                **rates(s[~y], s[y], cut),
                clean_n=clean.sum(),
                clean_fpr=(s[clean] > cut).mean() if clean.any() else np.nan,
                fixed_fpr=(s[~y] > zcut).mean(),
                fixed_tpr=(s[y] > zcut).mean(),
                fixed_clean=(s[clean] > zcut).mean() if clean.any() else np.nan,
            )
        )
        part = contributions(y, s)
        other = []
        for i, j in axis:
            b, k = min(i + 32, j), min(i + 191, j)
            rank = ranks[i:b].mean()
            normal = ~y[j : j + 192]
            recovery = ranks[j : j + 192][normal]
            ev.append(
                dict(
                    **item,
                    start=start + i,
                    end=start + j,
                    length=j - i,
                    major=(i, j) == major,
                    rank=ranks[i:j].mean(),
                    onset=rank,
                    sustain=ranks[b:j].mean() if b < j else np.nan,
                    ap=part[i:j].sum(),
                    early=part[i:b].sum(),
                    mid=part[b:k].sum(),
                    late=part[k:j].sum(),
                    hit=(s[i:j] > cut).mean(),
                    on_hit=(s[i:b] > cut).mean(),
                    recovery=recovery.mean() if len(recovery) else np.nan,
                    recovery_fpr=(s[j : j + 192][normal] > cut).mean()
                    if len(recovery)
                    else np.nan,
                )
            )
            if (i, j) != major:
                other.append(rank)
        if d in ("PSM", "SWAT"):
            i, j = major
            keep = np.ones(len(s), bool)
            keep[i:j] = False
            normal = ~y[j : j + 192]
            if d == "SWAT":
                assert i + start == 722828 and normal.sum() == 192
            longest.append(
                dict(
                    **item,
                    without=average_precision_score(y[keep], s[keep]),
                    major_ap=part[i:j].sum(),
                    other_ap=part[keep].sum(),
                    onset=ranks[i : i + 32].mean(),
                    sustain=ranks[i + 32 : j].mean(),
                    full=ranks[i + 191 : j].mean(),
                    other_onsets=np.mean(other),
                    recovery=ranks[j : j + 192][normal].mean()
                    if normal.any()
                    else np.nan,
                    **(strikes(s[j : j + 192][normal] > cut) if normal.any() else {}),
                )
            )
    return records, ev, longest, diag, geo


def boot(job):
    t, year, k = job
    return block_ap(TASKS[t]["truth"], TASKS[t][year][k], DRAWS[t])


def average(df, keys):
    sub = df[df.seed.isin(["2026", "2027"])]
    assert sub.groupby(keys).size().eq(2).all()
    return pd.concat(
        [
            df,
            sub.groupby(keys, as_index=False).mean(numeric_only=True).assign(seed=MEAN),
        ],
        ignore_index=True,
    )


def summarize(results, blocks):
    rows, ev, big, attr, g = zip(*results)

    def frame(lists):
        return pd.DataFrame([row for group in lists for row in group])

    rec = frame(rows)
    save("records", rec)
    save("longest", average(frame(big), ["domain", "file", "task", "arm"]))
    key = ["domain", "file", "arm"]
    group = ["seed", *key]
    units = rec.groupby(group, as_index=False).mean(numeric_only=True)
    units = average(units, key)
    save("units", units)
    main = units.groupby(["seed", "domain", "arm"], as_index=False).mean(
        numeric_only=True
    )
    save("main", main)
    attr = average(frame(attr), ["domain", "file", "task", "arm"])
    save("attribution", attr)
    save("ablation", attr.groupby(["seed", "domain", "arm"], as_index=False).AP.mean())
    geo = average(pd.DataFrame([v for v in g if v]), ["domain", "file", "task"])
    save("geometry", geo)
    save(
        "space", geo.groupby(["seed", "domain"], as_index=False).mean(numeric_only=True)
    )
    event = frame(ev)
    event = average(
        event, ["domain", "file", "task", "arm", "start", "end", "length", "major"]
    )
    save("events", event)
    for dom in DOM:
        u = event[event.domain == dom]
        ap = u.groupby(group).ap.sum()
        idx = units[units.domain == dom].set_index(group).AP
        np.testing.assert_allclose(ap.sort_index(), idx.sort_index(), atol=1e-11)
    event["bucket"] = pd.cut(
        event.length, [0, 32, 191, np.inf], labels=["short", "medium", "long"]
    )
    save(
        "phases",
        event[event.domain.isin(DOM)]
        .groupby(["seed", "domain", "arm", "bucket"], observed=True, as_index=False)
        .agg(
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
        .pipe(normalize),
    )
    pairs = []
    device = []
    focus = {}
    for d in [*DOM, "SWAT", "SKAB"]:
        sub = units[units.domain == d]
        n = sub.file.nunique()
        assert n == dict(PSM=1, SMD=28, SWAT=1, SKAB=33)[d]
        comparisons = PAIRS if d in DOM else [(k, "Z") for k in ARMS[1:]]
        for m, b in comparisons:
            if n == 1:
                draw = byseed([blocks[d, y, m] - blocks[d, y, b] for y in YEARS])
            for y in [*map(str, YEARS), MEAN]:
                h = sub[sub.seed == y].set_index(["arm", "file"]).sort_index()
                h = h.select_dtypes("number")
                diff = h.loc[m] - h.loc[b]
                v = diff.AP
                bs = v.values[DRAWS[d]].mean(1) if n > 1 else draw[y]
                row = dict(
                    seed=y,
                    domain=d,
                    arm=m,
                    reference=b,
                    **diff.mean().to_dict(),
                    **interval(bs),
                )
                if d in DOM:
                    focus.setdefault((y, m, b), []).append((v.mean(), bs))
                if n > 1:
                    pos = v.clip(lower=0)
                    row.update(
                        wins=(v > 0).sum(),
                        ties=(v == 0).sum(),
                        losses=(v < 0).sum(),
                        median=v.median(),
                        top3=pos.nlargest(3).sum() / pos.sum() if pos.sum() else np.nan,
                        without37=v.drop("machine-3-7").mean()
                        if d == "SMD"
                        else np.nan,
                    )
                    for t, value in v.items():
                        device.append(
                            dict(
                                seed=y,
                                domain=d,
                                arm=m,
                                reference=b,
                                file=t,
                                delta=value,
                            )
                        )
                pairs.append(row)
    for (y, m, b), parts in focus.items():
        val, bs = zip(*parts)
        pairs.append(
            dict(
                seed=y,
                domain="equal",
                arm=m,
                reference=b,
                AP=np.mean(val),
                **interval(np.mean(bs, 0)),
            )
        )
    save("paired", pairs)
    save("device_delta", device)
    parent = pd.read_csv(V6 / "release/metrics.csv", dtype={"seed": str})
    for r in main[(main.arm == "Z") & main.domain.isin(["SWAT", "SKAB"])].itertuples():
        z = parent[
            (parent.seed == r.seed)
            & (parent.domain == r.domain)
            & (parent.model == "B3")
        ]
        assert abs(z.AP.item() - r.AP) < 1e-10


def normalize(t):
    cols = ["ap", "early", "mid", "late"]
    t.loc[t.domain == "SMD", cols] /= 28
    return t


def run():
    global TASKS, CUTS, DRAWS
    for y in YEARS:
        wait(folder(y) / "sealed.json")
    start = time.monotonic()
    CUTS = {y: read(folder(y) / "weights.json")["fits"] for y in YEARS}
    TASKS = load()
    rng = np.random.default_rng(CFG["bootstrap"])
    DRAWS = {d: rng.integers(n, size=(1000, n)) for d, n in [("SMD", 28), ("SKAB", 33)]}
    jobs = []
    for t in ("PSM", "SWAT"):
        n = (len(TASKS[t]["truth"]) + 1023) // 1024
        DRAWS[t] = rng.multinomial(n, np.full(n, 1 / n), size=1000)
        jobs.extend((t, y, k) for y in YEARS for k in (Q if t == "PSM" else ARMS))
    with mp.get_context("fork").Pool(10) as pool:
        results = pool.map(compute, [(t, y) for t in TASKS for y in YEARS], chunksize=1)
        path = ROOT / "blocks.npz"
        if not path.exists():
            np.savez(path, v=pool.map(boot, jobs, chunksize=1))
        blocks = dict(zip(jobs, np.load(path)["v"]))
    summarize(results, blocks)
    write(ROOT / "measure.json", dict(seconds=time.monotonic() - start))
    print("complete")


if __name__ == "__main__":
    run()
