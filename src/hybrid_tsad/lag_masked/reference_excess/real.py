"""Complete point and range scores, clean windows, event ranks, and paired AP intervals."""

import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

from ..conditional_validity import common as cv
from ..conditional_validity.real import ranks
from .common import (
    MAIN,
    OUT,
    OLD,
    SHARD,
    COMPARISONS,
    plans,
    config,
    subjects,
    table,
    domain,
    iqr,
)
from .banks import read_bank
from .score import relation
from .uncertainty import full_draws


@lru_cache(None)
def previous():
    return (
        pd.read_csv(OLD / "metrics.csv", float_precision="round_trip")
        .set_index(["task", "panel", "seed", "method"])
        .sort_index()
    )


def input_axis(task):
    from ..fusion_evaluate import labels, RAW
    from ..fusion_normal import skdata
    from ..data import Target

    if task.startswith("sk_"):
        r = pd.read_csv(OUT / "tables" / "segments.csv").iloc[int(task[3:])]
        assert r.scored
        values, labels_f = (
            skdata(r.file),
            pd.read_csv(RAW / r.file, sep=";").anomaly.to_numpy(),
        )
        assert cv.entries(task)[0]["input"] == r.file
        return r.file, (values, 0), labels_f > 0, bool(r.ranked)
    x = Target(task)
    assert x.identity["numeric"] == cv.entries(task)[0]["input"]
    assert x.origin + 191 <= cv.axis(task)[0] and cv.axis(task)[1] <= x.origin + len(
        x.x
    )
    return task, (x.x, x.origin), np.asarray(labels(task)) > 0, True


def clean_and_large(x, labels, a, b):
    """Never used to determine a score or threshold."""
    from ..conditional_validity.match import allowed

    x, origin = x  # raw signals can be test-only (SWaT), labels use absolute times
    assert a >= origin + 191 and b <= origin + len(x) and b <= len(labels)
    t = np.arange(a, b)
    clean = t[allowed(labels, t)]
    if not len(clean):
        return clean - a, clean - a, np.nan
    r = []
    for ix in range(0, len(clean), 1024):
        g = clean[ix : ix + 1024] - origin
        vals = x[g[:, None] + np.arange(-31, 1)].astype(float)
        d = np.abs(vals[:, 16:].mean(1) - vals[:, :16].mean(1))
        r.append(np.log1p(np.quantile(d, 0.90, axis=1)))
    ch = np.concatenate(r)
    cut = np.quantile(ch, 0.9)
    return clean - a, clean[ch >= cut] - a, cut


def system_fields(task):
    u = np.concatenate(
        [np.load(OUT / "fields" / (r["file"] + "_u.npy")) for r in cv.entries(task)]
    )
    old = np.concatenate([cv.bank(r["file"]) for r in cv.entries(task)])
    cv.close(u[:, 0], old, 2e-5)
    return old, u[:, 1]


def tail(key, dist, positions, thresholds, rows, limit, cmps):
    for group, idx in positions.items():
        for label, x in dist.items():
            s = x[idx]
            d = dict(**key, group=group, series=label, n=len(s), large_cut=limit)
            if len(s):
                d.update(
                    mean=s.mean(),
                    iqr=iqr(s),
                    zero=np.mean(s == 0),
                    median=np.median(s),
                    q95=np.quantile(s, 0.95),
                    q99=np.quantile(s, 0.99),
                    versus_T_iqr=iqr(s) / max(iqr(dist["Time"][idx]), 1e-12),
                )
                if label in thresholds:
                    d.update(alarm=np.mean(s > thresholds[label]))
            rows["tails"].append(d)
        if len(idx):
            a = dist["add_Uniform"][idx]
            b = dist["add_Excess"][idx]
            rows["scale_effect"].append(
                dict(
                    **key,
                    group=group,
                    n=len(idx),
                    rise=np.mean(b > a),
                    equal=np.mean(b == a),
                    add_old=a.mean(),
                    add_new=b.mean(),
                    add_delta=(b - a).mean(),
                    raw_ratio=cmps[1][idx].mean() / max(cmps[0][idx].mean(), 1e-15),
                )
            )


def panel_eval(task, file, panel, x, labels, old, new, rows):
    from ..fusion_evaluate import assess

    dom = domain(task)
    start = cv.axis(task)[0]
    a, b = cv.axis(task)[2][panel]
    y = labels[a:b]
    pos = np.flatnonzero(y)
    clean, large, limit = clean_and_large(x, labels, a, b)
    positions = dict(
        negative=np.flatnonzero(~y), clean=clean, large=large, positive=pos
    )
    plan = None
    if task in cv.tasks():
        plan = plans(task, panel)
        assert np.array_equal(clean, plan["clean"] - a) and np.array_equal(
            pos, plan["case"] - a
        )
    ids = np.cumsum(np.r_[0, np.diff(pos) > 1])
    if plan is not None:
        assert np.array_equal(ids, plan["event"])
    key = dict(task=task, file=file, domain=dom, panel=panel)
    sl = slice(a - start, b - start)
    v0, v = old[sl], new[sl]
    values = []
    obs = []
    for seed in cv.SEEDS:
        meta = dict(**key, seed=seed)
        base = cv.cfg(seed)
        c = config(seed)
        s = read_bank(task, panel, seed)
        thresholds = dict(
            Time=base["thresholds"]["base"],
            Uniform=base["thresholds"]["uniform"],
            Excess=c["threshold"],
            **{"E-S": base["thresholds"]["combined"]},
        )
        m = assess(y, a, {"Excess": s["Excess"]}, thresholds, meta, False)[0][0]
        precision = {}
        percent = {}
        for method, scores in s.items():
            if method == "Excess":
                row = m
            else:
                row = dict(
                    previous().loc[task, panel, seed, method].to_dict(),
                    **meta,
                    method=method,
                )
            assert len(scores) == len(y) and int(row["positives"]) == len(pos)
            r, rank, _ = ranks(
                scores, pos, clean if len(clean) else positions["negative"]
            )
            cv.close(
                [
                    r.mean(),
                    rank.mean(),
                    (scores[~y] > thresholds[method]).mean(),
                    (scores[y] > thresholds[method]).mean(),
                ],
                [row["AP"], row["ROC_AUC"], row["fpr"], row["tpr"]],
                1e-9,
            )
            precision[method], percent[method] = r, rank
            rows["complete"].append(row)
        obs.extend([precision[k].mean() for k in MAIN])
        values.extend([s[k] for k in MAIN])
        extra = {
            "add_Uniform": base["k"] * relation(v0, base),
            "add_Excess": c["k"] * relation(v, c),
        }
        for name in ("Uniform", "Excess"):
            cv.close(s["Time"] + extra["add_" + name], s[name], 1e-9)
        tail(meta, {**s, **extra}, positions, thresholds, rows, limit, (v0, v))
        if plan is None:
            continue
        for hi, lo in COMPARISONS:
            effect = precision[hi] - precision[lo]
            dr = percent[hi] - percent[lo]
            for width in cv.WIDTHS:
                ok = plan["dist"] <= width
                tag = dict(**meta, width=width, comparison=hi + "-" + lo)
                rows["ap_parts"].append(
                    dict(
                        **tag,
                        n=len(effect),
                        supported_count=int(ok.sum()),
                        inside=effect[ok].sum() / len(effect),
                        outside=effect[~ok].sum() / len(effect),
                        delta=effect.mean(),
                        positive_rank_change=dr.mean(),
                        event_rank_change=cv.mean_event(dr, ids).mean(),
                    )
                )
                for j, (left, right) in enumerate(zip(plan["starts"], plan["stops"])):
                    r = np.flatnonzero(ids == j)
                    support = ok[r]
                    assert right - left == len(r)
                    rows["events"].append(
                        dict(
                            **tag,
                            event=j,
                            start=left,
                            stop=right,
                            n=len(r),
                            paired=int(support.sum()),
                            rank_lo=percent[lo][r].mean(),
                            rank_hi=percent[hi][r].mean(),
                            change=dr[r].mean(),
                            precision_lo=precision[lo][r].mean(),
                            precision_hi=precision[hi][r].mean(),
                            score_lo=s[lo][pos[r]].mean(),
                            score_hi=s[hi][pos[r]].mean(),
                            contribution=effect[r].sum() / len(pos),
                            inside=effect[r[support]].sum() / len(pos),
                            outside=effect[r[~support]].sum() / len(pos),
                        )
                    )
    draws, events, blocks, tiny = full_draws(y, a, task, panel, values)
    cv.close(obs, draws[0], 1e-10)
    vals = draws.reshape(cv.NREP + 1, 3, len(MAIN)).mean(1)
    cv.archive(OUT / "intervals" / f"{task}_{panel}.npz", AP=vals, fixed=tiny)
    rows["ap_clusters"].append(dict(**key, events=events, blocks=blocks, fixed=tiny))


def run(i, n):
    assert (OUT / "sealed.json").exists()
    work = sorted(subjects(), key=lambda k: -(cv.axis(k)[1] - cv.axis(k)[0]))
    rows = defaultdict(list)
    for task in work[i::n]:
        file, x, y, valid = input_axis(task)
        if not valid:
            continue
        old, new = system_fields(task)
        for panel in ("public", "query") if task in cv.tasks() else ("public",):
            panel_eval(task, file, panel, x, y, old, new, rows)
        print(task, flush=True)
    for name, records in rows.items():
        table(f"{name}_{i}", records, SHARD / "full")


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
