"""Reduce each device/file before averaging seeds and pairing branch comparisons."""

import numpy as np
import pandas as pd
from ..conditional_validity import common as cv
from ..conditional_validity.statistics import concentration
from .common import OUT, SHARD, MAIN, COMPARISONS, METRICS, LEGACY, table
from .synth import report as controlled_report
from .distributions import report as distribution_report

D = ["domain", "panel"]
M = D + ["width"]


def fetch(folder, name):
    paths = sorted((SHARD / folder).glob(name + "_*.csv"))
    assert paths
    return pd.concat(
        [pd.read_csv(p, float_precision="round_trip") for p in paths], ignore_index=True
    )


def summarize(x, idx, values):
    f = x.groupby(idx)[list(values)].agg(["mean", "std", "min", "max"])
    f.columns = ["_".join(col) for col in f.columns]
    return f.reset_index()


def summary(x, columns):
    return x.groupby(columns, as_index=False).mean(numeric_only=True)


def intervals(x, fixed):
    lo, hi = (None, None) if fixed else np.quantile(x[1:], [0.025, 0.975])
    return dict(mean=x[0], lo=lo, hi=hi)


def split_methods(a, idx, values):
    y = a.set_index(idx + ["method"])[list(values)]
    assert y.index.is_unique
    out = []
    for t, base in COMPARISONS:
        aa, bb = [y.xs(k, level="method") for k in (t, base)]
        row = aa - bb
        row["relative_AP"] = row.AP / bb.AP.replace(0, np.nan)
        row["comparison"] = t + "-" + base
        out.append(row.reset_index())
    return pd.concat(out, ignore_index=True)


def ap_intervals(cluster):
    by_file = []
    by_domain = []
    for (d, panel), frame in cluster.groupby(D):
        units = []
        for file, f in frame.groupby("file"):
            curves = []
            for r in f.itertuples():
                with np.load(OUT / "intervals" / f"{r.task}_{panel}.npz") as z:
                    assert bool(z["fixed"]) == r.fixed
                    curves.append(z["AP"])
            value = np.mean(curves, 0)
            units.append(value)
            for j, method in enumerate(MAIN):
                by_file.append(
                    dict(
                        domain=d,
                        panel=panel,
                        file=file,
                        method=method,
                        **intervals(value[:, j], f.fixed.all()),
                    )
                )
            for a, b in COMPARISONS:
                val = value[:, MAIN.index(a)] - value[:, MAIN.index(b)]
                by_file.append(
                    dict(
                        domain=d,
                        panel=panel,
                        file=file,
                        method=a + "-" + b,
                        **intervals(val, f.fixed.all()),
                    )
                )
        agg = np.mean(units, 0)
        header = dict(
            domain=d,
            panel=panel,
            n_files=len(units),
            segments=len(frame),
            sparse=frame.fixed.sum(),
        )
        for j, method in enumerate(MAIN):
            by_domain.append(
                dict(**header, method=method, **intervals(agg[:, j], frame.fixed.all()))
            )
        for a, b in COMPARISONS:
            val = agg[:, MAIN.index(a)] - agg[:, MAIN.index(b)]
            by_domain.append(
                dict(**header, method=a + "-" + b, **intervals(val, frame.fixed.all()))
            )
    table("file_intervals", by_file)
    return table("ap_intervals", by_domain)


def full():
    metrics = list(METRICS)
    data = table(
        "complete",
        fetch("full", "complete").sort_values(D + ["task", "seed", "method"]),
    )
    assert (
        len(data) == 1116
        and not data.duplicated(["task", "panel", "method", "seed"]).any()
    )
    files = table(
        "file_seed",
        data.groupby(D + ["file", "seed", "method"], as_index=False)[metrics].mean(),
    )
    seeds = table(
        "full_seed",
        files.groupby(D + ["seed", "method"], as_index=False)[metrics].mean(),
    )
    f = table("full", summarize(seeds, D + ["method"], metrics))
    parent = pd.read_csv(LEGACY / "full_seed.csv").merge(
        seeds, on=D + ["method", "seed"], validate="one_to_one"
    )
    assert len(parent) == 54
    for m in metrics:
        cv.close(parent[m + "_x"], parent[m + "_y"], 1.0e-10)
    file_d = table("file_pairs", split_methods(files, D + ["file", "seed"], metrics))
    pairs = table("paired_seed", split_methods(seeds, D + ["seed"], metrics))
    g = table(
        "paired_full", summarize(pairs, D + ["comparison"], metrics + ["relative_AP"])
    )
    clustered = table("ap_clusters", fetch("full", "ap_clusters"))
    paired = ap_intervals(clustered)
    ap_join = paired.merge(
        g, left_on=D + ["method"], right_on=D + ["comparison"], validate="one_to_one"
    )
    cv.close(ap_join["mean"], ap_join.AP_mean, 1.0e-9)
    assert len(ap_join) == 18
    ap_join = paired.merge(f, on=D + ["method"], validate="one_to_one")
    cv.close(ap_join["mean"], ap_join.AP_mean, 1.0e-9)
    assert len(ap_join) == 18
    units = table(
        "file_summary", summarize(file_d, D + ["comparison", "file"], metrics)
    )
    effects = []
    for (dom, panel, cmp), values in units.groupby(D + ["comparison"]):
        for q in metrics:
            z = values[q + "_mean"]
            effects.append(
                dict(
                    domain=dom,
                    panel=panel,
                    comparison=cmp,
                    metric=q,
                    delta=z.mean(),
                    all_up=int((values[q + "_min"] > 0).sum()),
                    all_down=int((values[q + "_max"] < 0).sum()),
                    **concentration(z),
                )
            )
    table("device_effect", effects)
    assert (
        units[units.domain == "SMD"].groupby(["panel", "comparison"]).size() == 28
    ).all()
    # Matched support does not alter prevalence in this full-axis accounting.
    p = table("ap_parts", fetch("full", "ap_parts"))
    cv.close(p.inside + p.outside, p.delta, 1e-10)
    q = table(
        "ap_support",
        p.groupby(M + ["comparison"], as_index=False)[
            ["delta", "inside", "outside", "positive_rank_change", "event_rank_change"]
        ].mean(),
    )
    ref = q.merge(g, on=D + ["comparison"])
    cv.close(ref.delta, ref.AP_mean, 1.0e-10)
    events = table("events", fetch("full", "events"))
    by = ["task", "panel", "seed", "comparison", "width"]
    agg = (
        events.groupby(by, as_index=False)[["contribution", "inside", "outside"]]
        .sum()
        .merge(p, on=by, validate="one_to_one")
    )
    cv.close(agg.delta, agg.contribution, 1e-9)
    for field in ("inside", "outside"):
        cv.close(agg[field + "_x"], agg[field + "_y"], 1e-9)
    event_summary = events.groupby(
        M + ["task", "event", "start", "stop", "n", "paired", "comparison"],
        as_index=False,
    )[
        [
            "rank_lo",
            "rank_hi",
            "change",
            "precision_lo",
            "precision_hi",
            "score_lo",
            "score_hi",
            "contribution",
            "inside",
            "outside",
        ]
    ].mean()
    table("event_summary", event_summary)
    focus = pd.read_csv(LEGACY / "cases.csv")[
        ["task", "panel", "width", "event", "start", "stop"]
    ]
    examples = focus.merge(event_summary, how="left")
    assert len(examples) == 9 and examples["n"].max() == 4852
    table("cases", examples)
    tails = table("tails", fetch("full", "tails"))
    shifts = table("scale_effect", fetch("full", "scale_effect"))
    for d, tag, keys, cols in [
        (
            tails,
            "tail_summary",
            ["group", "series"],
            ["mean", "iqr", "zero", "median", "q95", "q99", "versus_T_iqr", "alarm"],
        ),
        (
            shifts,
            "scale_summary",
            ["group"],
            ["rise", "equal", "add_old", "add_new", "add_delta", "raw_ratio"],
        ),
    ]:
        y = d.groupby(D + keys + ["file"], as_index=False)[cols].mean()
        r = y.groupby(D + keys, as_index=False)[cols].mean()
        r["files"] = y.groupby(D + keys)[cols[0]].count().to_numpy()
        table(tag, r)
    print(
        "Checked all fixed panels, 54 historical seed rows, event AP and paired intervals.",
        flush=True,
    )


def matched():
    support = table("support", fetch("matched", "support"))
    assert len(support) == 116 and support[support.width == 0.50].n.sum() == 46266
    v = table("matched_stages", fetch("matched", "matched_stages"))
    idx = M + ["stage", "field", "component"]
    cols = [
        "case",
        "control",
        "gap",
        "win",
        "neg_case",
        "neg_control",
        "zero_case",
        "zero_control",
        "both_negative",
        "both_nonpos",
        "erased_gap",
    ]
    table("stage_summary", v.groupby(idx, as_index=False)[cols].mean())
    paired = table("paired_events", fetch("matched", "paired_events"))
    keys = ["task", "panel", "width", "start", "stop"]
    cases = pd.read_csv(LEGACY / "cases.csv")[keys].merge(paired, validate="one_to_one")
    assert len(cases) == 3
    table("case_wins", cases)
    raw = table("matched_seed", fetch("matched", "matched_seed"))
    metrics = ["case", "control", "gap", "win", "point_win", "auc"]
    seeds = table(
        "matched_macro_seed",
        raw.groupby(M + ["seed", "score"], as_index=False)[metrics].mean(),
    )
    table("matched_summary", summarize(seeds, M + ["score"], metrics))
    joins = seeds.merge(pd.read_csv(LEGACY / "matched.csv"), on=M + ["score"])
    for c in ["win", "gap", "auc"]:
        group = joins.groupby(M + ["score"])
        cv.close(group[c].mean(), group[c + "_mean"].first(), 1e-9)
    effects = table("unit_effects", fetch("matched", "unit_effects"))
    lines = []
    for (d, panel, w), x in support[support.n > 0].groupby(M):
        vals = []
        cols = None
        for r in x.itertuples():
            p = OUT / "matched" / f"{r.task}_{panel}_{w}.npz"
            with np.load(p) as f:
                names = f["keys"].tobytes().decode().splitlines()
                if cols is None:
                    cols = names
                assert cols == names and bool(f["tiny"]) == r.sparse
                vals.append(f["values"])
        matrix = np.stack(vals)
        total = matrix.mean(0)
        key = dict(
            domain=d, panel=panel, width=w, devices=len(x), fixed=int(x["sparse"].sum())
        )
        results = dict(zip(cols, total.T))
        for i, name in enumerate(cols):
            z = matrix[:, 0, i]
            lines.append(
                dict(
                    **key,
                    term=name,
                    **intervals(total[:, i], x["sparse"].all()),
                    **concentration(z),
                )
            )
        for kind in ("win", "auc", "gap"):
            for t, b in COMPARISONS:
                a = cols.index(kind + "_" + t)
                j = cols.index(kind + "_" + b)
                data = matrix[:, :, a] - matrix[:, :, j]
                lines.append(
                    dict(
                        **key,
                        term=kind + "_" + t + "-" + b,
                        **intervals(data.mean(0), x["sparse"].all()),
                        **concentration(data[:, 0]),
                    )
                )
        cv.close(
            results["signed_gap_end"],
            results["negative_gap_end"] + results["positive_gap_end"],
            1e-9,
        )
    agg = table("matched_intervals", lines)
    prev = pd.read_csv(LEGACY / "endpoint.csv")
    check = agg[agg.term == "signed_gap_end"].merge(
        prev[prev.term == "peer_term"], on=M, validate="one_to_one"
    )
    assert len(check) == 8
    cv.close(check.mean_x, check.mean_y, 2e-5)
    dist = effects.pivot(
        index=["domain", "panel", "width", "task"], columns="term", values="mean"
    ).reset_index()
    for method in MAIN:
        for quantity in ("win", "gap", "auc"):
            z = agg[agg.term == quantity + "_" + method].set_index(M).sort_index()
            m = seeds[seeds.score == method].groupby(M)[quantity].mean().sort_index()
            cv.close(z["mean"], m, 1e-9)
    table("matched_devices", dist)
    print(
        "Checked matched marginals, clustering, the frozen secant and device coverage.",
        flush=True,
    )


def run():
    full()
    matched()
    controlled_report()
    distribution_report()


if __name__ == "__main__":
    run()
