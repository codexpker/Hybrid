"""Rebuild the paired experiment from public CSVs, without checkpoints or labels."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ..time_generic_attribution.tables import (
    M,
    READ,
    DIAG,
    RECORD,
    PANEL,
    FILE,
    load,
    check,
    summarize,
)
from ..time_generic_attribution.contrasts import spread
from .design import DOC

PAIRS = [("Interaction", "Normal"), ("Interaction", "Pair"), ("Pair", "Normal")]
REFERENCE = [
    ("Interaction", "Base"),
    ("Interaction", "Generic"),
    ("Normal", "Base"),
    ("Pair", "Generic"),
]
EVENT = RECORD + ["start", "stop", "length"]


def paired(df, idx, metrics, pairs=PAIRS):
    assert not df.duplicated(idx + ["arm"]).any()
    indexed = df.set_index(idx + ["arm"])[metrics].sort_index()
    rows = []
    for a, b in pairs:
        x = indexed.xs(a, level="arm")
        y = indexed.xs(b, level="arm")
        assert x.index.equals(y.index)
        rows.append((x - y).assign(comparison=a + "-" + b))
    return pd.concat(rows).reset_index()


def file_spread(df, metrics, keep_seed=False):
    result = []
    index = PANEL + ["comparison"] + (["seed"] if keep_seed else [])
    for k, x in df.groupby(index):
        assert len(x) == {"SMD": 28, "SKAB": 33}[k[0]]
        for m in metrics:
            row = dict(zip(index, k), metric=m, **spread(x[m]))
            if not keep_seed:
                row.update(
                    all_up=x[m + "_wins"].eq(3).sum(),
                    all_down=x[m + "_losses"].eq(3).sum(),
                )
            result.append(row)
    return pd.DataFrame(result)


def models(metrics, hist, pairs=PAIRS, reference=REFERENCE, arm_count=3):
    assert len(metrics) == 93 * 3 * arm_count
    assert not metrics.duplicated(RECORD + ["arm", "seed"]).any()
    assert (
        metrics.groupby(RECORD)[["lo", "hi", "n", "positives"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert np.isfinite(metrics[M + READ]).all().all()
    full = metrics.groupby(FILE + ["seed", "arm"], as_index=False)[M + READ].mean()
    seed = full.groupby(PANEL + ["arm", "seed"], as_index=False)[M + READ].mean()
    files = paired(full, FILE + ["seed"], M + READ, pairs)
    diff = files.groupby(PANEL + ["comparison", "seed"], as_index=False)[
        M + READ
    ].mean()
    file_means = summarize(files, FILE + ["comparison"], M, True)
    units = file_means[file_means.domain.isin(["SMD", "SKAB"])]
    by_files = files[files.domain.isin(["SMD", "SKAB"])]
    history = hist.groupby(FILE + ["seed", "arm"], as_index=False)[M].mean()
    combined = pd.concat([full[FILE + ["arm", "seed", *M]], history], ignore_index=True)
    combined_seed = combined.groupby(PANEL + ["arm", "seed"], as_index=False)[M].mean()
    extra = (
        paired(combined, FILE + ["seed"], M, reference)
        .groupby(PANEL + ["seed", "comparison"], as_index=False)[M]
        .mean()
    )
    for v in (seed, diff):
        check(v.AP, v.own_AP + v.read_AP + v.order_gap + v.cosine_gap)
    diag = diff.groupby(PANEL + ["comparison"], as_index=False)[READ + M].mean()
    return dict(
        main=summarize(combined_seed, PANEL + ["arm"], M),
        by_seed=combined_seed,
        paired=summarize(diff, PANEL + ["comparison"], M, True),
        effects=diff,
        historical_differences=summarize(extra, PANEL + ["comparison"], M, True),
        historical_seed=extra,
        by_file=full,
        device_seed=by_files,
        devices=units[units.domain.eq("SMD")],
        skab_files=units[units.domain.eq("SKAB")],
        device_summary=file_spread(units, M),
        device_spread_seed=file_spread(by_files, M, True),
        reading=diag,
        reading_seed=seed,
        reading_by_file=files,
        reading_means=seed.groupby(PANEL + ["arm"], as_index=False)[M + READ].mean(),
    )


def events(rows, parts, pairs=PAIRS, *, archived_mae=None):
    cols = [
        "rank",
        "precision",
        "hit",
        "own_rank",
        "joint_rank",
        "read_rank",
        "own_mse",
        "joint_mse",
        "value",
        "direct",
        "cosine",
        "ap_part",
        "read_part",
        "own_precision",
        "joint_precision",
        "direct_precision",
        "read_event_side",
        "read_normal_side",
    ]
    assert not rows.duplicated(EVENT + ["seed", "arm"]).any()
    if archived_mae is None:
        assert np.isfinite(rows[cols]).all().all()
    else:
        optional = ["own_mse", "joint_mse", "direct", "cosine", "direct_precision"]
        limited = rows.arm.eq(archived_mae) & rows.panel.eq("public")
        assert rows.loc[limited, optional].isna().all().all()
        assert np.isfinite(rows.loc[~limited, cols]).all().all()
        assert np.isfinite(rows.loc[limited, [k for k in cols if k not in optional]]).all().all()
    per = paired(rows, EVENT + ["seed"], cols, pairs)
    joined = per.merge(
        parts,
        on=RECORD + ["start", "stop", "seed", "comparison"],
        validate="one_to_one",
    )
    check(joined["normal_side"] + joined["event_side"], joined["rank"])
    check(joined["read_event_side"] + joined["read_normal_side"], joined["read_rank"])
    raw = rows.groupby(EVENT + ["arm"], as_index=False)[cols].mean()
    details = []
    for a, b in pairs:
        f = joined.loc[joined.comparison.eq(a + "-" + b)]
        values = f.groupby(EVENT)[cols + ["normal_side", "event_side"]].mean()
        x = raw[raw.arm.eq(b)].set_index(EVENT)[cols]
        y = raw[raw.arm.eq(a)].set_index(EVENT)[cols]
        result = pd.concat(
            [
                x.add_prefix("ref_"),
                y.add_prefix("new_"),
                values[cols].add_prefix("delta_"),
                values[["normal_side", "event_side"]],
            ],
            axis=1,
        ).reset_index()
        factor = result.groupby(FILE).task.transform("nunique") * result.groupby(
            PANEL
        ).file.transform("nunique")
        result["macro_AP_change"] = result.delta_ap_part / factor
        result["macro_read_change"] = result.delta_read_part / factor
        for k in ("rank", "ap_part", "read_rank"):
            check(result["new_" + k] - result["ref_" + k], result["delta_" + k])
        details.append(result.assign(comparison=a + "-" + b))
    return pd.concat(details, ignore_index=True)


def rank_counts(frame, metrics):
    """Recover the integer rank numerator. A tied point pair counts as 1/2.

    After averaging over three seeds, a mathematical tie may appear as a
    nonzero change near 1e-17. Preserve the exported float and count signs
    via exact half-pairs relative to the same record's point negatives.
    """
    scope = metrics[RECORD + ["n", "positives"]].drop_duplicates()
    y = frame.merge(scope, on=RECORD, how="left", validate="many_to_one")
    assert len(y) == len(frame) and y.n.gt(y.positives).all()
    y["rank_pairs2"] = 2 * 3 * y.length * (y.n - y.positives)
    x = y.delta_rank * y.rank_pairs2
    assert (x - np.rint(x)).abs().max() < 0.01
    y["rank_delta_pairs2"] = np.rint(x).astype("int64")
    return y.drop(columns=["n", "positives"])


def event_summary(frame):
    rows = []
    chosen = []
    for (domain, panel, comp), f in frame.groupby(PANEL + ["comparison"]):
        long = f.length.ge(f.groupby("task").length.transform("median"))
        if panel == "query":
            if domain == "PSM":
                chosen.append(
                    f.sort_values(
                        ["length", "task", "start"], ascending=[False, True, True]
                    )
                    .head(1)
                    .assign(case="longest")
                )
            for ascending, case in [
                (False, "largest AP increase"),
                (True, "largest AP decrease"),
            ]:
                chosen.append(
                    f.sort_values(
                        ["macro_AP_change", "task", "start"],
                        ascending=[ascending, True, True],
                    )
                    .head(1)
                    .assign(case=case)
                )
        for size, g in [("all", f), ("short", f[~long]), ("long", f[long])]:
            if not len(g):
                continue
            r = dict(
                domain=domain,
                panel=panel,
                comparison=comp,
                duration=size,
                events=len(g),
                points=g.length.sum(),
                up=g.rank_delta_pairs2.gt(0).sum(),
                down=g.rank_delta_pairs2.lt(0).sum(),
                tie=g.rank_delta_pairs2.eq(0).sum(),
                AP_up=g.macro_AP_change.gt(0).sum(),
                AP_down=g.macro_AP_change.lt(0).sum(),
                read_harm_ref=g.ref_read_rank.lt(0).sum(),
                read_harm_new=g.new_read_rank.lt(0).sum(),
            )
            for col in ["macro_AP_change", "macro_read_change"]:
                r[col] = g[col].sum()
                r[col + "_top3"] = spread(g[col])["top3"]
            for col in [
                "delta_rank",
                "ref_rank",
                "new_rank",
                "normal_side",
                "event_side",
                "ref_read_rank",
                "new_read_rank",
                "delta_read_rank",
                "delta_hit",
            ]:
                r[col] = g[col].mean()
                r[col + "_by_length"] = np.average(g[col], weights=g.length)
            rows.append(r)
    return pd.DataFrame(rows), pd.concat(chosen, ignore_index=True)


def aggregate_risks(levels, pairs=PAIRS):
    f = levels[levels["count"] > 0].copy()
    g = f.groupby(FILE + ["seed", "arm", "group"], as_index=False)[DIAG].mean()
    each = g.groupby(PANEL + ["seed", "arm", "group"], as_index=False)[DIAG].mean()
    b = paired(g, FILE + ["seed", "group"], DIAG, pairs)
    return dict(
        risk=each.groupby(PANEL + ["arm", "group"], as_index=False)[DIAG].mean(),
        risk_effects=b.groupby(PANEL + ["comparison", "group"], as_index=False)[
            DIAG
        ].mean(),
        risk_by_file=b,
    )


def evaluate(root):
    metrics = load(root, "metrics")
    frames = models(metrics, load(root, "references"))
    frames.update(aggregate_risks(load(root, "levels")))
    frames["events"] = rank_counts(
        events(load(root, "events_seed"), load(root, "rank_parts")), metrics
    )
    summary, chosen = event_summary(frames["events"])
    frames.update(event_summary=summary, cases=chosen)
    pv = frames["paired"].merge(
        summary[summary.duration.eq("all")],
        on=PANEL + ["comparison"],
        validate="one_to_one",
    )
    assert len(pv) == 18
    check(pv.AP, pv.macro_AP_change)
    rv = frames["reading"].merge(
        summary[summary.duration.eq("all")],
        on=PANEL + ["comparison"],
        validate="one_to_one",
    )
    check(rv.read_AP, rv.macro_read_change)
    for name, df in frames.items():
        df.to_csv(root / (name + ".csv"), index=False, lineterminator="\n")
    return frames


def diagnostics(root):
    for tag, metrics in [
        (
            "source",
            [
                "mean",
                "median",
                "sd",
                "p05",
                "p25",
                "p75",
                "p95",
                "p99",
                "win",
                "tie",
                "both_win",
                "opposed",
                "auc",
                "ap",
            ],
        ),
        (
            "source_risk",
            [
                "mean",
                "sd",
                "median",
                "p05",
                "p25",
                "p75",
                "p95",
                "p99",
                "own_mse",
                "joint_mse",
                "gain",
                "cross_mse",
                "jensen_gap",
                "diagonal_distance",
                "cross_distance",
            ],
        ),
    ]:
        data = load(root, tag)
        keys = ["kind", "source", "role", "offset"] + (
            ["direction"] if tag == "source" else []
        )
        out = []
        for field in ("real", "syn"):
            df = data.loc[data.kind.eq(field)]
            change = paired(df, keys + ["seed"], metrics)
            for s, v in [(df, "arm"), (change, "comparison")]:
                g = s.groupby(keys + [v])
                avg = g[metrics].mean()
                avg["seeds"] = g.size()
                for m in metrics:
                    avg[m + "_sd"] = g[m].std()
                    avg[m + "_positive"] = (
                        g[m].apply(lambda x: (x > 0).sum())
                        if v == "comparison"
                        else np.nan
                    )
                out.append(avg.reset_index().rename(columns={v: "statistic"}))
        pd.concat(out, ignore_index=True).to_csv(
            root / (tag + "_summary.csv"), index=False, lineterminator="\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DOC)
    p.add_argument("--part", choices=("real", "source", "all"), default="all")
    args = p.parse_args()
    if args.part != "source":
        evaluate(args.root)
    if args.part != "real":
        diagnostics(args.root)
