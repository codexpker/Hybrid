"""Frozen CSV inputs -> event, file, seed and experiment contrasts. No checkpoints needed."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from .contrasts import ORDER, CONTRASTS, effects, spread
from .design import DOC, SEEDS

PANEL = ["domain", "panel"]
FILE = PANEL + ["file"]
RECORD = FILE + ["task"]
CELL = ["representation", "objective"]
M = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr"]
READ = [
    "own_AP",
    "joint_AP",
    "read_AP",
    "own_auc",
    "joint_auc",
    "read_auc",
    "direct_AP",
    "order_gap",
    "cosine_gap",
    "own_event",
    "joint_event",
    "own_negative",
    "joint_negative",
    "event_rank",
    "score_negative",
    "score_event",
]
DIAG = [
    "official",
    "own",
    "joint",
    "own_mse",
    "joint_mse",
    "gain_mse",
    "direct",
    "cosine",
]
STATS = ["mean", "std", "min", "max"]


def load(root, name):
    return pd.read_csv(root / (name + ".csv"), float_precision="round_trip")


def check(x, y):
    np.testing.assert_allclose(x, y, atol=1.0e-10, rtol=0)


def paired(frame, keys, metrics):
    """Subtract within exactly the same seed, file, and time panel."""
    idx = frame.set_index(keys + CELL)[metrics].sort_index()
    assert idx.index.is_unique
    arms = {k: idx.xs(k, level=CELL) for k in ORDER}
    first = arms[ORDER[0]]
    assert all(first.index.equals(a.index) for a in arms.values())
    assert len(first) * 4 == len(frame)
    result = effects({k: a.to_numpy(float) for k, a in arms.items()})
    return pd.concat(
        [
            pd.DataFrame(diff, index=first.index, columns=metrics).assign(
                comparison=key
            )
            for key, diff in result.items()
        ]
    ).reset_index()


def summarize(frame, keys, metrics, with_sign=False):
    assert not frame.duplicated(keys + ["seed"]).any()
    group = frame.groupby(keys)
    assert group.size().eq(len(SEEDS)).all() and set(frame.seed) == set(SEEDS)
    summary = group[metrics].agg(STATS)
    summary.columns = [a if b == "mean" else a + "_" + b for a, b in summary.columns]
    summary.insert(0, "seeds", group.size())
    if with_sign:
        neat = frame.set_index(keys + ["seed"])[metrics]
        for k in metrics:
            data = neat[k].unstack("seed").reindex(columns=SEEDS)
            summary[k + "_wins"] = data.gt(0).sum(axis=1)
            summary[k + "_ties"] = data.eq(0).sum(axis=1)
            summary[k + "_losses"] = data.lt(0).sum(axis=1)
            if k == "AP":
                for s in SEEDS:
                    summary[f"AP_{s}"] = data[s]
    return summary.reset_index()


def interactions(changes):
    grouped = changes.set_index(PANEL + ["comparison"])
    frames = []
    for c in CONTRASTS:
        d = grouped.xs(c, level="comparison")[M]
        frames.append(d.stack().rename(c))
    full = pd.concat(frames, axis=1)
    # Include seed-to-seed dispersion of I separately from variation between devices.
    for suffix in ["std", "min", "max", "wins", "ties", "losses"]:
        sub = grouped.xs("interaction", level="comparison")[
            [f"{k}_{suffix}" for k in M]
        ]
        sub.columns = M
        full["I_" + suffix] = sub.stack()
    full.index.names = PANEL + ["metric"]
    return full.reset_index()


def factors(metrics):
    assert np.isfinite(metrics[M]).all().all()
    assert (
        metrics.groupby(RECORD)[["lo", "hi", "n", "positives"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert metrics.groupby(RECORD + CELL).size().eq(3).all()
    assert not metrics.duplicated(RECORD + CELL + ["seed"]).any()
    # One SKAB file has two eligible segments. Segments share its file weight.
    units = metrics.groupby(FILE + CELL + ["seed"], as_index=False)[M + READ].mean()
    seed = units.groupby(PANEL + CELL + ["seed"], as_index=False)[M + READ].mean()
    main = summarize(seed, PANEL + CELL, M)
    diff = paired(units, FILE + ["seed"], M)
    paired_seed = diff.groupby(PANEL + ["comparison", "seed"], as_index=False)[M].mean()
    estimates = summarize(paired_seed, PANEL + ["comparison"], M, True)
    files = summarize(diff, FILE + ["comparison"], M, True)
    devices = files[files.domain.eq("SMD")]
    spread_rows = []
    for (d, p, c), q in files[files.domain.isin(["SMD", "SKAB"])].groupby(
        PANEL + ["comparison"]
    ):
        for k in M:
            spread_rows.append(
                dict(
                    domain=d,
                    panel=p,
                    comparison=c,
                    metric=k,
                    **spread(q[k]),
                    all_up=q[k + "_wins"].eq(3).sum(),
                    all_down=q[k + "_losses"].eq(3).sum(),
                )
            )
    return {
        "main": main,
        "by_seed": seed,
        "effects": paired_seed,
        "paired": estimates,
        "interaction": interactions(estimates),
        "devices": devices,
        "skab_files": files[files.domain.eq("SKAB")],
        "device_summary": pd.DataFrame(spread_rows),
        "diagnostics": seed.groupby(PANEL + CELL, as_index=False)[M + READ].mean(),
    }


def contribution(events):
    ids = RECORD + ["representation", "start", "stop", "length"]
    assert events.groupby(ids + ["objective"]).size().eq(3).all()
    assert not events.duplicated(ids + ["objective", "seed"]).any()
    # Mean over the three repeats of exactly the same event. AP contributions sum to
    # the frame-weighted AP of this record, not to an event-balanced AP.
    measure = [
        "value",
        "rank",
        "precision",
        "hit",
        "own_mae",
        "joint_mae",
        "own_mse",
        "joint_mse",
        "direct",
        "cosine",
        "read_rank",
        "read_part",
        "ap_part",
    ]
    x = events.groupby(ids + ["objective"])[
        measure + ["event_side", "normal_side"]
    ].mean()
    b, g = [x.xs(c, level="objective") for c in ("Base", "Generic")]
    assert b.index.equals(g.index)
    diff = g[measure] - b[measure]
    check(diff["rank"], g.event_side + g.normal_side)
    out = pd.concat(
        [
            b[measure].add_prefix("base_"),
            g[measure].add_prefix("generic_"),
            diff.add_prefix("delta_"),
            g[["event_side", "normal_side"]],
        ],
        axis=1,
    ).reset_index()
    # Each task contributes equally within the file, each file equally within the panel.
    scale = out.groupby(FILE).task.transform("nunique") * out.groupby(
        PANEL
    ).file.transform("nunique")
    out["macro_AP_change"] = out.delta_ap_part / scale
    out["macro_read_change"] = out.delta_read_part / scale
    out["macro_base_read"] = out.base_read_part / scale
    out["macro_generic_read"] = out.generic_read_part / scale
    return out


def focus(events):
    cases = []
    for domain in ["PSM", "SMD"]:
        sub = events[
            (events.representation == "Time")
            & (events.domain == domain)
            & (events.panel == "query")
        ]
        if sub.empty:
            continue
        if domain == "PSM":
            cases.append(
                sub.sort_values(
                    ["length", "task", "start"], ascending=[False, True, True]
                )
                .iloc[:1]
                .assign(case="longest")
            )
        for ascending, case in (
            (False, "largest AP increase"),
            (True, "largest AP decrease"),
        ):
            cases.append(
                sub.sort_values(
                    ["macro_AP_change", "task", "start"],
                    ascending=[ascending, True, True],
                )
                .iloc[:1]
                .assign(case=case)
            )
    return pd.concat(cases, ignore_index=True)


def event_summary(events):
    out = []
    for (dom, panel, rep), sub in events.groupby(PANEL + ["representation"]):
        # Long means at or above that task's median event duration; no label-based tuning.
        long = sub.length.ge(sub.groupby("task").length.transform("median"))
        for k, x in [("all", sub), ("long", sub[long]), ("short", sub[~long])]:
            if x.empty:
                continue
            n = dict(
                domain=dom,
                panel=panel,
                representation=rep,
                duration=k,
                events=len(x),
                points=x.length.sum(),
                up=x.delta_rank.gt(0).sum(),
                down=x.delta_rank.lt(0).sum(),
                read_harm_base=x.base_read_rank.lt(0).sum(),
                read_harm_generic=x.generic_read_rank.lt(0).sum(),
            )
            for q in [
                "macro_AP_change",
                "macro_read_change",
                "macro_base_read",
                "macro_generic_read",
            ]:
                n[q] = x[q].sum()
                n[q + "_top3"] = spread(x[q])["top3"]
            for q in [
                "delta_rank",
                "event_side",
                "normal_side",
                "base_read_rank",
                "generic_read_rank",
            ]:
                n[q] = x[q].mean()
                n[q + "_pooled_by_length"] = np.average(x[q], weights=x.length)
            out.append(n)
    return pd.DataFrame(out)


def tables(raw):
    metrics = load(raw, "metrics")
    frames = factors(metrics)
    events = contribution(load(raw, "events_seed"))
    event_rows = event_summary(events)
    group = PANEL + ["representation"]
    for rep in ["Time", "FrFT"]:
        rows = event_rows[
            (event_rows.representation == rep) & event_rows.duration.eq("all")
        ].set_index(PANEL)
        dif = (
            frames["paired"]
            .set_index(PANEL + ["comparison"])
            .xs("Generic-" + rep, level="comparison")
        )
        check(rows.macro_AP_change, dif.loc[rows.index, "AP"])
        for name in ["Base", "Generic"]:
            d = (
                frames["diagnostics"]
                .set_index(group + ["objective"])
                .xs((rep, name), level=CELL)
            )
            check(rows["macro_" + name.lower() + "_read"], d.loc[rows.index, "read_AP"])
    risk = load(raw, "levels")
    assert risk[DIAG].notna().all().all()
    risk = risk.groupby(PANEL + CELL + ["group"], as_index=False)[DIAG].mean()
    read = (
        metrics[metrics.domain.eq("SMD")]
        .groupby(FILE + CELL, as_index=False)[READ + ["AP", "read_harmed", "events"]]
        .mean()
    )
    read_stat = []
    for (panel, rep), g in read.groupby(["panel", "representation"]):
        by = g.set_index(["file", "objective"])
        b, g = [by.xs(k, level="objective") for k in ("Base", "Generic")]
        for name, val in [
            ("Base", b.read_AP),
            ("Generic", g.read_AP),
            ("change", g.read_AP - b.read_AP),
        ]:
            read_stat.append(
                dict(panel=panel, representation=rep, measure=name, **spread(val))
            )
    # Descriptive partition of the two panels with both MSE columns. Membership
    # is post hoc, cannot be used by a detector, and never changes any row weight.
    q = events[(events.panel == "query") & (events.representation == "Time")].copy()
    assert q.delta_joint_mse.notna().all()
    q["joint_error"] = np.where(q.delta_joint_mse.lt(0), "lower", "not lower")
    by_error = q.groupby(["domain", "joint_error"], as_index=False).agg(
        events=("task", "size"),
        points=("length", "sum"),
        rank_down=("delta_rank", lambda x: int((x < 0).sum())),
        rank_change=("delta_rank", "mean"),
        event_side=("event_side", "mean"),
        normal_side=("normal_side", "mean"),
        macro_AP_change=("macro_AP_change", "sum"),
    )
    return {
        **frames,
        "prediction_events": by_error,
        "events": events,
        "event_summary": event_rows,
        "cases": focus(events),
        "risk": risk,
        "read_devices": read,
        "read_distribution": pd.DataFrame(read_stat),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DOC)
    p.add_argument("--output", type=Path, default=DOC)
    a = p.parse_args()
    frames = tables(a.input)
    a.output.mkdir(exist_ok=True, parents=True)
    for k, v in frames.items():
        v.to_csv(a.output / (k + ".csv"), index=False, lineterminator="\n")
    print({k: len(v) for k, v in frames.items()})


if __name__ == "__main__":
    main()
