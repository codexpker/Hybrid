"""Conditionally paired real panels. Only load scores after verifying the common matching plan."""

import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

from .common import (
    BLOCK,
    COMP,
    LAYER,
    OLD,
    OUT,
    PLAN,
    SEEDS,
    WIDTHS,
    archive,
    axis,
    bank,
    cfg,
    close,
    digest,
    entries,
    factors,
    index,
    mean_event,
    table,
    tasks,
    win,
)
from .statistics import auc, exp_draw, intervals

MAIN = ("Time", "R0", "Relation", "Uniform", "E-S")
PAIRED = (("E-S", "Time"), ("Uniform", "Time"), ("E-S", "Uniform"), ("Relation", "R0"))
SCORES = (*COMP, *MAIN)


@lru_cache(None)
def released():
    return (
        pd.read_csv(OLD / "metrics.csv")
        .set_index(["task", "panel", "seed", "method"])
        .sort_index()
    )


@lru_cache(None)
def registry():
    return pd.concat(
        pd.read_csv(p) for p in sorted((OUT / "shards").glob("plan_index_*.csv"))
    ).set_index(["task", "panel"])


def ranks(values, cases, clean):
    """Each positive's percentile among point negatives and precision at its own score (ties included)."""
    all_points = np.arange(len(values))
    is_negative = np.ones(len(values), bool)
    is_negative[cases] = False
    pos = values[cases]
    positive = np.sort(pos)
    s = np.sort(values)
    precision = (len(pos) - np.searchsorted(positive, pos)) / (
        len(s) - np.searchsorted(s, pos)
    )

    def cdf(x):
        a = np.sort(values[x])
        return (np.searchsorted(a, pos, "left") + np.searchsorted(a, pos, "right")) / (
            2 * len(a)
        )

    return precision, cdf(all_points[is_negative]), cdf(clean)


def load_scores(task, panel, seed, u, p):
    domain = "PSM" if task == "PSM" else "SMD"
    a, b = p["bounds"]
    name = f"score_{panel}_{task}_{seed}"
    meta = index()[name]
    assert [meta["start"], meta["stop"]] == [a, b] and meta["input"] == entries(task)[
        0
    ]["input"]
    head = cfg(seed)
    assert head["model"] == meta["model"]
    with bank(name) as f:
        d = {key: f[key].astype(np.float64) for key in f.files}
    q, k, w = factors(seed)
    v = u / q
    d["R0"] = v.mean(1)
    err = [
        close(d["Relation"], v @ w, 1e-9),
        close(d["E-S"], d["Time"] + k * d["Relation"], 1e-9),
        close(d["Uniform"], d["Time"] + k * d["R0"], 1e-9),
    ]
    if panel == "query":
        for key, status in [("E-U", domain), ("E-Z", "Z")]:
            h = cfg(seed, status)
            assert h["model"] == head["model"]
            err.append(
                close(
                    d[key], d["Time"] + h["k"] * ((u / h["scale"]) @ h["weights"]), 1e-9
                )
            )
    d.update(zip(COMP, u.T))
    return d, max(err)


def full(key, d, p, rows, error):
    """Keep official prevalence. Decompose AP by the precision assigned to each labelled endpoint."""
    a, b = p["bounds"]
    i = p["case"] - a
    n = p["clean"] - a
    neg = np.ones(b - a, dtype=bool)
    neg[i] = False
    ok = p["dist"] <= max(WIDTHS)
    e = p["event"]
    metrics = released().loc[(key["task"], key["panel"], key["seed"])]
    q, k, w = factors(key["seed"])
    precision, ranks_n, ctr = {}, {}, {}
    for score in (*MAIN, "E-U", "E-Z", *COMP):
        if score not in d:
            continue
        s = d[score]
        pv, rank, clean = ranks(s, i, n)
        precision[score] = pv
        ranks_n[score] = rank
        ctr[score] = clean
        summary = dict(
            **key,
            score=score,
            matched_case_n=ok.sum(),
            missed_case_n=(~ok).sum(),
            versus_clean_event=mean_event(clean, e).mean(),
            versus_clean_point=clean.mean(),
            supported_vs_clean=mean_event(clean[ok], e[ok]).mean()
            if ok.any()
            else None,
            unsupported_vs_clean=mean_event(clean[~ok], e[~ok]).mean()
            if (~ok).any()
            else None,
            endpoint_negative_iqr=np.subtract(*np.quantile(s[neg], [0.75, 0.25])),
            clean_q50=np.median(s[n]),
            clean_q95=np.quantile(s[n], 0.95),
            clean_q99=np.quantile(s[n], 0.99),
        )
        # Separate presentation-scale statistics for contributions to the sum.
        if score in ("Relation", "R0", "Time"):
            summary["weighted_iqr"] = summary["endpoint_negative_iqr"] * (
                k if score != "Time" else 1
            )
            summary["weighted_q99"] = summary["clean_q99"] * (
                k if score != "Time" else 1
            )
        if score in metrics.index:
            old = metrics.loc[score]
            assert len(s) == int(old.points) and len(i) == int(old.positives)
            close(pv.mean(), old.AP, 1e-10)
            close(rank.mean(), old.ROC_AUC, 1e-10)
            hit = s > old.cut
            close(hit[neg].mean(), old.fpr, 1e-10)
            close(hit[i].mean(), old.tpr, 1e-10)
            summary.update(
                AP=old.AP,
                ROC_AUC=old.ROC_AUC,
                VUS_PR=old.VUS_PR,
                VUS_ROC=old.VUS_ROC,
                cut=old.cut,
                fpr=old.fpr,
                tpr=old.tpr,
                tpr5=old.tpr5,
                clean_fpr=hit[n].mean(),
                score_identity_error=error,
            )
        rows["distribution"].append(summary)
    for left, right in (*PAIRED[:3], ("E-U", "E-S")):
        if left not in d:
            continue
        gains = precision[left] - precision[right]
        shift = ranks_n[left] - ranks_n[right]
        contrast = f"{left} vs {right}"
        g = dict(**key, contrast=contrast)
        rows["attribution"].append(
            dict(
                **g,
                ap_delta=gains.mean(),
                supported_ap_term=gains[ok].sum() / len(i),
                unsupported_ap_term=gains[~ok].sum() / len(i),
                event_rank_delta=mean_event(shift, e).mean(),
                point_rank_delta=shift.mean(),
                rank_up=int((mean_event(shift, e) > 0).sum()),
                rank_down=int((mean_event(shift, e) < 0).sum()),
            )
        )
        for j, (lo, hi) in enumerate(zip(p["starts"], p["stops"])):
            idx = e == j
            rows["event_rank"].append(
                dict(
                    **g,
                    event=j,
                    start=lo,
                    stop=hi,
                    duration=hi - lo,
                    coverage=ok[idx].mean(),
                    rank_old=ranks_n[right][idx].mean(),
                    rank_new=ranks_n[left][idx].mean(),
                    delta_rank=shift[idx].mean(),
                    ap_term=gains[idx].sum() / len(i),
                    precision_delta=gains[idx].mean(),
                )
            )
    return ctr


def local_pair(p, ok, ends, v):
    i, j = [np.searchsorted(ends, p[k][ok]) for k in ("case", "ctl")]
    assert np.array_equal(ends[i], p["case"][ok]) and np.array_equal(
        ends[j], p["ctl"][ok]
    )
    # Match the same channel and mask. Do not select or infer a fault location from labels.
    g, w = [], []
    names = []
    for stage, array in (("view", v), ("channel", v.mean(1))):
        dd = (array[i] - array[j]).reshape(len(i), -1, len(COMP))
        g.extend(np.mean(dd, axis=1, dtype=np.float64).T)
        w.extend(np.mean(win(dd), axis=1).T)
        names.extend(f"{stage}/{c}" for c in COMP)
    return names, np.stack(g, 1), np.stack(w, 1)


def contrast_names(panel):
    return PAIRED + ((("E-U", "E-S"),) if panel == "query" else ())


def process_width(key, p, ends, views, all_values, rows):
    width = key["width"]
    ok = p["dist"] <= width
    if not ok.any():
        return
    base = int(p["bounds"][0])
    case, ctl = p["case"][ok] - base, p["ctl"][ok] - base
    event = p["event"][ok]
    blocks = p["ctl"][ok] // BLOCK
    unique, counts = np.unique(event, return_counts=True)
    weights = np.repeat(1.0 / counts, counts)
    names, local_d, local_w = local_pair(p, ok, ends, views)
    labels = (*names, *SCORES, *(("E-U",) if key["panel"] == "query" else ()))
    contrasts = contrast_names(key["panel"])
    vector = []
    for seed, values in zip(SEEDS, all_values):
        q, k, w = factors(seed)

        def matrix(idx):
            return np.column_stack(
                [values[score][idx] for score in labels[len(names) :]]
            )

        pos, neg = matrix(case), matrix(ctl)
        d = pos - neg
        gap = np.column_stack([local_d, d])
        paired = np.column_stack([local_w, win(d)])
        start = mean_event(gap, event)
        probs = mean_event(paired, event)
        ev_avg, pr_avg = start.mean(0), probs.mean(0)
        med = np.median(start, axis=0)
        for j, name in enumerate(labels):
            out = dict(
                **key,
                seed=seed,
                score=name,
                n=len(event),
                events=len(unique),
                blocks=len(np.unique(blocks)),
                gap=ev_avg[j],
                median_event_gap=med[j],
                win=pr_avg[j],
                point_gap=gap[:, j].mean(),
                point_win=paired[:, j].mean(),
            )
            if j >= len(names):
                x, y = pos[:, j - len(names)], neg[:, j - len(names)]
                out["auc"] = auc(x, y, weights, weights)
                out["event_auc"] = np.mean(
                    [auc(x[event == r], y[event == r]) for r in unique]
                )
                if name in COMP:
                    m = COMP.index(name)
                    out.update(
                        q_gap=ev_avg[j] / q[m],
                        equal_term=k * 0.25 * ev_avg[j] / q[m],
                        fit_term=k * w[m] * ev_avg[j] / q[m],
                    )
                    close(out["auc"], auc(x / q[m], y / q[m], weights, weights), 1e-10)
            rows["device_seed"].append(out)
        complete = [gap, paired]
        for left, right in contrasts:
            a, b = labels.index(left), labels.index(right)
            diff = paired[:, a] - paired[:, b]
            shift = probs[:, a] - probs[:, b]
            complete.append(diff[:, None])
            rows["paired_seed"].append(
                dict(
                    **key,
                    seed=seed,
                    contrast=f"{left} vs {right}",
                    delta=shift.mean(),
                    point_delta=diff.mean(),
                    median_event=np.median(shift),
                    rescued=np.average(diff.clip(min=0), weights=weights),
                    lost=np.average((-diff).clip(min=0), weights=weights),
                    up=int((shift > 0).sum()),
                    flat=int((shift == 0).sum()),
                    down=int((shift < 0).sum()),
                )
            )
        vector.append(np.column_stack(complete))
    typical = np.mean(vector, axis=0)
    tag = (key["task"], key["panel"], width)
    draws, tiny = exp_draw(typical, blocks, tag, event)
    nlab = len(labels)
    names_out = [f"{item}:{label}" for item in ("gap", "win") for label in labels]
    names_out.extend(f"delta:{a} vs {b}" for a, b in contrasts)
    assert draws.shape[1] == len(names_out)
    estimate = mean_event(typical, event)
    for i, r in enumerate(unique):
        rank = dict(
            **key,
            event=r,
            start=int(p["starts"][r]),
            stop=int(p["stops"][r]),
            pairs=counts[i],
        )
        for j, name in enumerate(labels):
            if "/" not in name:
                rank["gap_" + name] = estimate[i, j]
                rank["win_" + name] = estimate[i, nlab + j]
        rows["event_pairs"].append(rank)
    table_name = f"{tag[0]}_{tag[1]}_{tag[2]}"
    archive(
        OUT / "bootstrap" / f"{table_name}.npz",
        point=estimate.mean(0),
        draws=draws,
        tiny=tiny,
    )
    ci = intervals(draws) if not tiny else None
    for j, name in enumerate(names_out):
        rows["device_interval"].append(
            dict(
                **key,
                term=name,
                point=estimate[:, j].mean(),
                lo=ci[0, j] if not tiny else None,
                hi=ci[1, j] if not tiny else None,
                events=len(unique),
                blocks=len(np.unique(blocks)),
                sparse=tiny,
            )
        )


def run(i, n):
    rows = defaultdict(list)
    for task in tasks()[i::n]:
        origin, bound, panels = axis(task)
        data = np.concatenate([bank(r["file"]) for r in entries(task)])
        assert len(data) == bound - origin
        with np.load(LAYER / f"{task}.npz") as layer:
            ends = layer["ends"]
            views = layer["views"]
        for panel, (a, b) in panels.items():
            plan_path = PLAN / f"{task}_{panel}.npz"
            assert registry().loc[(task, panel)].plan_sha == digest(plan_path)
            with np.load(plan_path) as z:
                plan = dict(z)
            assert np.array_equal(plan["bounds"], [a, b])
            key = dict(task=task, domain="PSM" if task == "PSM" else "SMD", panel=panel)
            all_values = []
            for s in SEEDS:
                d, error = load_scores(
                    task, panel, s, data[a - origin : b - origin], plan
                )
                full(dict(**key, seed=s), d, plan, rows, error)
                all_values.append(d)
            for width in WIDTHS:
                process_width(
                    dict(**key, width=width), plan, ends, views, all_values, rows
                )
        print(task, "ok", flush=True)
    for name, data in rows.items():
        table(f"{name}_{i}", data, OUT / "shards")


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
