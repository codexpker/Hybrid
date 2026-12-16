"""Assemble public, non-signal tables from the independent matched plans and paired score summaries."""

import numpy as np
import pandas as pd

from .common import COMP, LAYER, OLD, OUT, PLAN, PUB, WIDTHS, close, digest, table
from .mechanism import CONTRASTS, NAMES
from .real import SCORES, contrast_names
from .statistics import concentration, intervals


def load(name):
    return pd.read_csv(PUB / (name + ".csv"))


def shards(name):
    return pd.concat(
        pd.read_csv(p, float_precision="round_trip")
        for p in sorted((OUT / "shards").glob(name + "_*.csv"))
    )


def collect():
    names = [
        "balance",
        "coverage",
        "event_support",
        "plan_index",
        "extraction",
        "rebuild",
        "distribution",
        "attribution",
        "event_rank",
        "device_seed",
        "paired_seed",
        "event_pairs",
        "device_interval",
    ]
    for name in names:
        f = shards(name)
        keys = [
            k
            for k in [
                "domain",
                "task",
                "panel",
                "width",
                "start",
                "seed",
                "score",
                "contrast",
                "stage",
                "covariate",
                "term",
                "part",
                "layer",
            ]
            if k in f
        ]
        if name != "device_interval":
            f = f.sort_values(keys)
        table(name, f)
    plans = load("plan_index")
    assert len(plans) == 58 and len(plans.task.unique()) == 29
    for r in plans.itertuples():
        assert digest(PLAN / f"{r.task}_{r.panel}.npz") == r.plan_sha
        assert digest(PLAN / f"{r.task}.npz") == r.covariates_sha
    ext = load("extraction")
    for r in ext.itertuples():
        assert digest(LAYER / f"{r.part}.npz") == r.sha
    assert len(ext) == 36 and len(load("rebuild")) == 72
    coverage = load("coverage")
    assert len(coverage) == 116 and (coverage.n_supported <= coverage.n_events).all()
    assert load("balance").maximum.max() <= 0.50000001
    scores = load("device_seed")
    key = ["task", "panel", "width", "score"]
    checks = shards("auc_check")
    full = scores[scores.score.isin(SCORES)].groupby(key).auc.mean().reset_index()
    check = full.merge(checks, on=key, validate="one_to_one")
    assert len(check) == len(checks) == len(full)
    close(check.auc_x, check.auc_y, 1e-10)


def syn_intervals():
    a = load("mechanism")
    labels = [(s, m) for s in ["local", "system"] for m in (*COMP, "R0", *NAMES)]
    pairs = []
    for ex in ("weak", "timing"):
        vals = []
        for k in range(6):
            with np.load(OUT / "ranks" / f"synthetic{k}.npz") as z:
                for key in z.files:
                    if key.startswith(ex):
                        vals.append(z[key])
        x = np.mean(vals, axis=0)
        for j, (stage, score) in enumerate(labels):
            mask = (a.experiment == ex) & (a.stage == stage) & (a.score == score)
            close(a.loc[mask, "auc"].to_numpy(), x[0, j], 1e-10)
            a.loc[mask, ["lo_auc", "hi_auc"]] = intervals(x[1:, j])
        for stage in ("local", "system"):
            for left, right in [
                *CONTRASTS,
                ("end", "diff"),
                ("abs", "diff"),
                ("sum", "diff"),
            ]:
                d = (
                    x[:, labels.index((stage, left))]
                    - x[:, labels.index((stage, right))]
                )
                lo, hi = intervals(d[1:])
                pairs.append(
                    dict(
                        experiment=ex,
                        stage=stage,
                        contrast=f"{left} vs {right}",
                        auc_delta=d[0],
                        lo_auc=lo,
                        hi_auc=hi,
                    )
                )
        for score in (*COMP, "R0", *NAMES):
            d = (
                x[:, labels.index(("system", score))]
                - x[:, labels.index(("local", score))]
            )
            lo, hi = intervals(d[1:])
            pairs.append(
                dict(
                    experiment=ex,
                    stage="system vs local",
                    contrast=score,
                    auc_delta=d[0],
                    lo_auc=lo,
                    hi_auc=hi,
                )
            )
    table("mechanism", a)
    table("mechanism_auc_contrasts", pairs)


def summarize(f, keys, metrics):
    return (
        f.groupby(keys, as_index=True)[metrics]
        .agg(["mean", "std", "min", "max"])
        .pipe(lambda v: v.set_axis(["_".join(p) for p in v.columns], axis=1))
        .reset_index()
    )


def performance():
    """Device means first, no exchange of public and query panels."""
    f = load("device_seed")
    ds = ["domain", "panel", "width"]
    k = ds + ["seed", "score"]
    measures = [
        "gap",
        "win",
        "auc",
        "event_auc",
        "point_win",
        "point_gap",
        "q_gap",
        "equal_term",
        "fit_term",
    ]
    z = f.groupby(k, as_index=False)[measures].mean()
    table("matched_seed", z)
    table("matched", summarize(z, ds + ["score"], measures))
    p = load("paired_seed")
    met = ["delta", "point_delta", "rescued", "lost"]
    a = p.groupby(ds + ["contrast", "seed"], as_index=False)[met].mean()
    table("contrast_seed", a)
    table("contrasts", summarize(a, ds + ["contrast"], met))
    # Locked metrics, with original per-file SKAB reduction rather than averaging all fragments directly.
    old = pd.read_csv(OLD / "metrics.csv")
    measures = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr"]
    seed = (
        old.groupby(["domain", "panel", "file", "seed", "method"], as_index=False)[
            measures
        ]
        .mean()
        .groupby(["domain", "panel", "seed", "method"], as_index=False)[measures]
        .mean()
    )
    table("full_seed", seed)
    table("full", summarize(seed, ["domain", "panel", "method"], measures))
    dev = []
    for group, subset in f[f.domain == "SMD"].groupby(["panel", "width"]):
        score = subset.groupby(["task", "score"]).win.mean().unstack()
        ap = (
            old[(old.panel == group[0]) & (old.domain == "SMD")]
            .groupby(["task", "method"])
            .AP.mean()
            .unstack()
        )

        def add(estimand, condition, x):
            dev.append(
                dict(
                    panel=group[0],
                    width=group[1],
                    estimand=estimand,
                    contrast=condition,
                    mean=x.mean(),
                    **concentration(x),
                )
            )

        for col in SCORES:
            add("paired_win", col + " vs chance", score[col] - 0.5)
        for left, r in contrast_names(group[0]):
            add("paired_win", f"{left} vs {r}", score[left] - score[r])
            if group[1] == max(WIDTHS) and left in ap and r in ap:
                add("full_AP", f"{left} vs {r}", ap[left] - ap[r])
    table("device_summary", dev)
    cases = load("event_pairs")
    t = cases[
        (cases.panel == "query") & (cases.task == "PSM") & (cases.width == max(WIDTHS))
    ].copy()
    t["length"] = t.stop - t.start
    t["delta"] = t["win_E-S"] - t.win_Time
    long = t[t.length >= 192]
    picked = pd.concat(
        [long.nlargest(1, "delta"), long.nsmallest(1, "delta"), t.nlargest(1, "length")]
    ).copy()
    picked["reason"] = ["gain", "loss", "longest"]
    event = load("event_rank")
    event = event[
        (event.panel == "query")
        & (event.task == "PSM")
        & (event.contrast == "E-S vs Time")
    ]
    e = event.groupby("start", as_index=False)[
        ["rank_old", "rank_new", "delta_rank", "ap_term", "coverage"]
    ].mean()
    table("cases", picked.merge(e, on="start", validate="many_to_one"))
    attr = load("attribution")
    close(attr.ap_delta, attr.supported_ap_term + attr.unsupported_ap_term, 1e-11)
    a = attr.groupby(["domain", "panel", "seed", "contrast"], as_index=False)[
        [
            "ap_delta",
            "supported_ap_term",
            "unsupported_ap_term",
            "event_rank_delta",
            "point_rank_delta",
            "rank_up",
            "rank_down",
        ]
    ].mean()
    table(
        "full_changes",
        a.groupby(["domain", "panel", "contrast"], as_index=False)
        .mean()
        .drop(columns="seed"),
    )
    check = (
        load("event_rank")
        .groupby(["domain", "panel", "task", "seed", "contrast"])
        .ap_term.sum()
    )
    close(
        check.values,
        attr.set_index(check.index.names).sort_index().ap_delta.values,
        1e-10,
    )


def real_intervals():
    f = load("device_interval")
    base = load("matched")
    results, devices = [], []
    for (domain, panel, width), section in f.groupby(["domain", "panel", "width"]):
        x, y, small = [], [], 0
        labels = []
        for task, t in section.groupby("task"):
            file = f"{task}_{panel}_{width}.npz"
            with (
                np.load(OUT / "bootstrap" / file) as z,
                np.load(OUT / "ranks" / file) as q,
            ):
                close(t.point.to_numpy(), z["point"], 1e-10)
                assert bool(q["tiny"]) == bool(z["tiny"])
                a = np.vstack([z["point"], z["draws"]])
                b = np.vstack([q["point"], q["draws"]])
                names = list(t.term)
                if x:
                    assert names == labels
                labels = names
                x.append(a)
                y.append(b)
                small += int(z["tiny"])
                for i, name in enumerate(SCORES):
                    lo, hi = intervals(b[1:, i]) if not q["tiny"] else (None, None)
                    devices.append(
                        dict(
                            task=task,
                            panel=panel,
                            width=width,
                            score=name,
                            auc=b[0, i],
                            lo=lo,
                            hi=hi,
                            sparse=bool(q["tiny"]),
                        )
                    )
        key = dict(
            domain=domain, panel=panel, width=width, n_units=len(x), fixed_sparse=small
        )
        joined = dict(zip(labels, np.mean(x, axis=0).T))
        joined.update(
            {
                "auc:" + name: column
                for name, column in zip(SCORES, np.mean(y, axis=0).T)
            }
        )
        for left, r in (*CONTRASTS, ("end", "diff"), ("abs", "diff"), ("sum", "diff")):
            for metric in ["win", "auc"]:
                joined[f"paired_{metric}:{left} vs {r}"] = (
                    joined[metric + ":" + left] - joined[metric + ":" + r]
                )
        for term, column in joined.items():
            quantity, name = term.split(":")
            if quantity == "auc":
                ref = base[
                    (base.domain == domain)
                    & (base.panel == panel)
                    & (base.width == width)
                    & (base.score == name)
                ]
                close(ref.auc_mean.values, column[0], 1e-10)
            lo, hi = intervals(column[1:]) if small < len(x) else (None, None)
            results.append(
                dict(
                    **key, quantity=quantity, score=name, value=column[0], lo=lo, hi=hi
                )
            )
    table("cluster", results)
    table("device_auc_interval", devices)


def matrix():
    records = []
    proxy = load("proxy")
    syn = load("mechanism")
    f = load("matched")
    for score in COMP:
        for label, sub in proxy[proxy.score == score].groupby("domain"):
            records.append(
                dict(
                    panel="proxy",
                    condition=label,
                    component=score,
                    level="system",
                    gap=sub.gap.mean(),
                    win=sub.win.mean(),
                    auc=sub.auc.mean(),
                    median=sub["median"].mean(),
                )
            )
        for r in syn[syn.score == score].itertuples():
            records.append(
                dict(
                    panel=r.experiment,
                    condition="paired",
                    component=score,
                    level=r.stage,
                    gap=r.gap,
                    win=r.win,
                    auc=r.auc,
                    median=r.median_background_gap,
                )
            )
        for r in f[(f.score == score) & (f.width == max(WIDTHS))].itertuples():
            records.append(
                dict(
                    panel="real",
                    condition=r.domain + " " + r.panel,
                    component=score,
                    level="system",
                    gap=r.gap_mean,
                    win=r.win_mean,
                    auc=r.auc_mean,
                    median=None,
                )
            )
    table("directions", records)


def run():
    collect()
    syn_intervals()
    performance()
    real_intervals()
    matrix()
    print(len(list(PUB.glob("*.csv"))), "tables. All identities checked.")


if __name__ == "__main__":
    run()
