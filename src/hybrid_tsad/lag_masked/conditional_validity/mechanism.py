"""Compare receiver-level views, the original system reduction, and the archived detector."""

from collections import defaultdict

import numpy as np
import pandas as pd

from .common import COMP, LAYER, NREP, OLD, SEEDS, close, factors, table, win
from .statistics import auc, cluster_samples, intervals

NAMES = ("Time", "Own", "FrFT", "Relation", "E-S", "Uniform")
STAGES = ("view", "local", "system")
CONTRASTS = (
    ("E-S", "Uniform"),
    ("Uniform", "Time"),
    ("E-S", "Time"),
    ("Relation", "R0"),
)


def columns(layer, panel, z, seed):
    v = layer[panel + "_view"]
    f = v.mean(2)
    u = layer[panel + "_u"]
    a = np.concatenate([z["normal"][None], z["weak"]]) if panel == "weak" else z[panel]
    q, k, w = factors(seed)
    labels, data = [], []
    # A view is evaluated separately before averaging *statistics*, never counted as a subject.
    for j, name in enumerate(COMP):
        labels.append(("view", name))
        data.append(v[..., j])
    for h, (level, x) in enumerate([("local", f), ("system", u)]):
        r0 = (x / q).mean(-1)
        for j, name in enumerate(COMP):
            labels.append((level, name))
            data.append(x[..., j, None])
        labels.append((level, "R0"))
        data.append(r0[..., None])
        for i, name in enumerate(NAMES):
            labels.append((level, name))
            data.append(a[:, :, i, h, None])
    values = np.concatenate(data, -1)
    return labels, values


def reduce_views(vals):
    """First 20 columns describe four components observed in five views."""
    shape = (*vals.shape[:-1], 4, 5)
    return np.concatenate([vals[..., :20].reshape(shape).mean(-1), vals[..., 20:]], -1)


def unit(x, pos, neg):
    # x has cell,background,metric axes. Keep paired changes; only marginal AUC crosses backgrounds.
    p = x[pos]
    n = x[neg]
    d = p.mean(0) - n.mean(0)
    metrics = np.array([auc(a, b) for a, b in zip(p.T, n.T)])
    return reduce_views(d), reduce_views(win(d)), reduce_views(metrics)


def run():
    rows, visrows = [], []
    records = defaultdict(list)
    for k in range(6):
        with np.load(LAYER / f"synthetic{k}.npz") as layer:
            lag, noise = int(layer["lag"]), float(layer["noise"])
            for panel in ["timing0", "timing1", "timing2", "weak"]:
                timing = panel != "weak"
                experiment = "timing" if timing else "weak"
                batch = int(panel[-1]) if timing else -1
                visible = layer[panel + "_visible"].sum(-1)
                support = layer[panel + "_support"]
                for cnt in range(6):
                    use = visible == cnt
                    visrows.append(
                        dict(
                            experiment=experiment,
                            bank=batch,
                            lag=lag,
                            noise=noise,
                            visible_views=cnt,
                            n=int(use.sum()),
                            view_any_rate=(support[use] > 0).mean()
                            if use.any()
                            else None,
                            sample_coverage=(support[use] / 16).mean()
                            if use.any()
                            else None,
                        )
                    )
                for seed in SEEDS:
                    with np.load(OLD / "mechanism" / f"controlled{seed}_{k}.npz") as z:
                        labels, x = columns(layer, panel, z, seed)
                    variants = (
                        [
                            ("paired", [2, 3], [0, 1]),
                            ("EL-EE", [2], [0]),
                            ("LE-LL", [3], [1]),
                        ]
                        if timing
                        else [("paired", [1, 2], [0]), ("+", [1], [0]), ("-", [2], [0])]
                    )
                    for visibility, keep in (
                        ("all", visible >= 0),
                        ("0-2", visible < 3),
                        ("3-5", visible >= 3),
                    ):
                        if not keep.any():
                            continue
                        for direction, p, n in variants:
                            d, v, au = unit(x[:, keep], p, n)
                            key = dict(
                                experiment=experiment,
                                bank=batch,
                                lag=lag,
                                noise=noise,
                                seed=seed,
                                visibility=visibility,
                                direction=direction,
                                n=int(keep.sum()),
                            )
                            for j, (stage, name) in enumerate(labels):
                                rows.append(
                                    dict(
                                        **key,
                                        stage=stage,
                                        score=name,
                                        gap=d[:, j].mean(),
                                        median=np.median(d[:, j]),
                                        win=v[:, j].mean(),
                                        auc=au[j],
                                    )
                                )
                            if direction == "paired" and visibility == "all":
                                records[experiment, seed, batch, k] = np.column_stack(
                                    [d, v]
                                )
    table("visibility", visrows)
    raw = table("mechanism_strata", rows)
    # Reconcile with the already released scores; earlier experiments remain the numerical reference.
    old = pd.concat([pd.read_csv(OLD / "mechanism" / f"syn{s}.csv") for s in SEEDS])
    prim = raw[(raw.visibility == "all") & (raw.direction == "paired")].copy()
    merged = prim.merge(
        old,
        left_on=["experiment", "bank", "lag", "noise", "seed", "stage", "score"],
        right_on=["experiment", "bank", "lag", "noise", "seed", "level", "method"],
        validate="one_to_one",
    )
    assert len(merged) == 3 * 4 * 6 * 2 * len(NAMES)
    error = close(merged.auc_x, merged.auc_y, 1e-10)
    print("Independent AUC reconciliation", len(merged), error)
    primary_cols = ["experiment", "seed", "stage", "score"]
    stats = ["gap", "win", "auc"]
    per = prim.groupby(primary_cols, as_index=False)[stats].mean()
    table("mechanism_seed", per)
    by = raw.groupby(
        ["experiment", "visibility", "direction", "stage", "score"], as_index=False
    )[stats].mean()
    table("mechanism_groups", by)
    for key in ["lag", "noise"]:
        table(
            "mechanism_" + key,
            prim.groupby(["experiment", key, "stage", "score"], as_index=False)[
                stats
            ].mean(),
        )
    sc = []
    for row in per[per.score.isin(COMP) & (per.stage != "view")].itertuples():
        j = COMP.index(row.score)
        q, kappa, w = factors(row.seed)
        v = row.gap / q[j]
        sc.append(
            dict(
                experiment=row.experiment,
                seed=row.seed,
                stage=row.stage,
                component=row.score,
                raw=row.gap,
                q_gap=v,
                equal_term=kappa * v * 0.25,
                fit_term=kappa * v * w[j],
            )
        )
    table("mechanism_scale", sc)
    # Shared resampling within each bank. The six timing layers have the same background RNG input.
    result, paired = [], []
    for ex in ("weak", "timing"):
        arrays, draws = [], []
        for unit_id in range(6 if ex == "weak" else 3):
            if ex == "weak":
                a = np.mean([records[ex, s, -1, unit_id] for s in SEEDS], 0)
            else:
                a = np.mean(
                    [records[ex, s, unit_id, k] for s in SEEDS for k in range(6)], 0
                )
            arrays.append(a)
            draws.append(cluster_samples(a, (ex, unit_id)))
        means = np.mean(draws, axis=0)
        assert means.shape == (NREP, 2 * len(labels))
        ci = intervals(means)
        z = np.concatenate(arrays)
        for j, (stage, name) in enumerate(labels):
            pick = per[
                (per.experiment == ex) & (per.stage == stage) & (per.score == name)
            ]
            i = j + len(labels)
            close(pick.win.mean(), z[:, i].mean(), 1e-11)
            close(pick.gap.mean(), z[:, j].mean(), 1e-11)
            result.append(
                dict(
                    experiment=ex,
                    stage=stage,
                    score=name,
                    backgrounds=len(z),
                    gap=z[:, j].mean(),
                    median_background_gap=np.median(z[:, j]),
                    lo_gap=ci[0, j],
                    hi_gap=ci[1, j],
                    win=z[:, i].mean(),
                    lo_win=ci[0, i],
                    hi_win=ci[1, i],
                    auc=pick.auc.mean(),
                    auc_sd=pick.auc.std(),
                )
            )
        for level in ("local", "system"):
            for a, b in CONTRASTS:
                ja = labels.index((level, a))
                jb = labels.index((level, b))
                delta = means[:, ja + len(labels)] - means[:, jb + len(labels)]
                lo, hi = intervals(delta)
                data = per[(per.experiment == ex) & (per.stage == level)].set_index(
                    "score"
                )
                paired.append(
                    dict(
                        experiment=ex,
                        stage=level,
                        contrast=f"{a} vs {b}",
                        win_delta=data.loc[a].win.mean() - data.loc[b].win.mean(),
                        lo_win=lo,
                        hi_win=hi,
                        auc_delta=data.loc[a].auc.mean() - data.loc[b].auc.mean(),
                    )
                )
    table("mechanism", result)
    table("mechanism_contrasts", paired)


if __name__ == "__main__":
    run()
