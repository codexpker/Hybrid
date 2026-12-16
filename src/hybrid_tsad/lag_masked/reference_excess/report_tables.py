"""Derive the text tables from full-precision CSVs for both readers and the HTML."""

import numpy as np
import pandas as pd


def table_blocks(root):
    def t(name):
        return pd.read_csv(
            root / "tables" / (name + ".csv"), float_precision="round_trip"
        )

    def row(*vals):
        return "|" + "|".join(str(v) for v in vals) + "|"

    def signed(n, p=4):
        return f"{n:+.{p}f}".replace("-", "−")

    def estimate(r, col="mean", p=4):
        label = signed(r[col], p)
        if pd.isna(r.lo):
            return label + " [单事件段]"
        return label + f" [{r.lo:.{p}f}, {r.hi:.{p}f}]".replace("-", "−")

    def arrow(old, new):
        return f"{100 * old:.2f}% → {100 * new:.2f}%"

    methods = ["Time", "Uniform", "Excess"]
    main = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr"]
    f = t("full").set_index(["domain", "panel", "method"])
    a = t("ap_intervals").set_index(["domain", "panel", "method"])
    g = t("paired_full").set_index(["domain", "panel", "comparison"])
    wins = t("matched_intervals").pivot(
        index=["domain", "panel", "width"], columns="term", values="mean"
    )
    s = t("support").groupby(["domain", "panel", "width"])[["n", "events"]].sum()
    z = (
        t("complete")
        .query("method=='Time' and seed==2025")
        .groupby(["domain", "panel"])[["events", "positives"]]
        .sum()
    )
    ap = (
        t("ap_support")
        .query("comparison=='Excess-Time'")
        .set_index(["domain", "panel", "width"])
    )
    ledger = (
        t("scale_ledger")
        .query("component=='total'")
        .set_index(["domain", "panel", "group"])
    )
    rise = t("scale_summary").set_index(["domain", "panel", "group"])
    tails = t("tail_summary").set_index(["domain", "panel", "group", "series"])
    rows = {
        n: []
        for n in [
            "FULL",
            "AP",
            "WINS",
            "SUPPORT",
            "SCALES",
            "LEDGER",
            "TAILS",
            "SYN",
            "SECANT",
        ]
    }
    axes = [(k, "public") for k in ["PSM", "SWAT", "SMD", "SKAB"]] + [
        ("PSM", "query"),
        ("SMD", "query"),
    ]
    for d, p in axes:
        key = d, p
        tag = d.replace("SWAT", "SWaT") + (" 公共" if p == "public" else " QUERY")
        for name in methods:
            r = f.loc[d, p, name]
            rows["FULL"].append(
                row(
                    tag if name == "Time" else "↳",
                    "T" if name == "Time" else name,
                    *[f"{r[c + '_mean']:.4f}" for c in main],
                )
            )
        cmp = g.loc[d, p, "Excess-Time"]
        rows["AP"].append(
            row(
                tag,
                estimate(a.loc[d, p, "Excess-Uniform"]),
                estimate(a.loc[d, p, "Excess-Time"]),
                f"{signed(cmp.AP_min)} 至 {signed(cmp.AP_max)}",
            )
        )
        o, b = ledger.loc[d, p, "clean"], ledger.loc[d, p, "positive"]
        rows["LEDGER"].append(
            row(
                tag,
                *(
                    signed(v)
                    for v in [o.feature_part, o.scale_part, o.net_change, b.net_change]
                ),
                f"{100 * rise.loc[d, p, 'clean'].rise:.2f}%",
            )
        )
        u, x = [tails.loc[d, p, "clean", q] for q in ("Uniform", "Excess")]
        rows["TAILS"].append(
            row(
                tag,
                f"{u.q99:.3f} → {x.q99:.3f}",
                arrow(u.alarm, x.alarm),
                arrow(
                    *[tails.loc[d, p, "large", q].alarm for q in ("Uniform", "Excess")]
                ),
            )
        )
        if d not in ("PSM", "SMD"):
            continue
        support = []
        for width in [0.50, 0.25]:
            k = d, p, width
            v = wins.loc[k]
            obs = s.loc[k]
            rows["WINS"].append(
                row(
                    tag,
                    f"{width:.2f}",
                    f"{obs.n:,} / {z.loc[key].positives:,}",
                    f"{obs.events} / {z.loc[key].events}",
                    *[f"{v['win_' + q]:.4f}" for q in methods],
                    f"{v['repair_Excess-Time']:.4f}",
                    f"{v['loss_Excess-Time']:.4f}",
                )
            )
            support.extend([signed(ap.loc[k].inside, 5), signed(ap.loc[k].outside, 5)])
        rows["SUPPORT"].append(row(tag, *support, signed(cmp.AP_mean, 5)))
    for (seed, method), h in t("scales").groupby(["seed", "method"], sort=False):
        q = h.set_index("component").loc[["end", "abs", "sum", "diff"]]
        r = q.iloc[0]
        rows["SCALES"].append(
            row(
                seed,
                method,
                " / ".join(f"{v:.4f}" for v in q.q75),
                *[f"{n:.4f}" for n in [r.iqr_T, r.iqr_R, r.k, r.threshold]],
            )
        )
    h = t("controlled_intervals").set_index(["cohort", "task", "direction", "method"])
    for task, tag, dirs in [
        ("timing", "四格", ["EL-EE", "LE-LL"]),
        ("weak", "0.35σ × 8", ["+", "-"]),
    ]:
        for co, direction in [
            ("existing", "paired"),
            ("confirm", "paired"),
            *(("confirm", c) for c in dirs),
        ]:
            title = (
                (
                    "确认"
                    if co == "confirm"
                    else ("旧三批" if task == "timing" else "旧批")
                )
                + " · "
                + {
                    "EL-EE": "EL 对 EE",
                    "LE-LL": "LE 对 LL",
                    "+": "正向",
                    "-": "负向",
                    "paired": tag,
                }[direction]
            )

            def entry(name):
                return h.loc[co, task, direction, name]

            rows["SYN"].append(
                row(
                    title,
                    *[f"{entry(n).auc:.4f}" for n in methods],
                    estimate(entry("Excess-Time"), "auc"),
                    estimate(entry("Excess-Uniform"), "auc"),
                )
            )
    terms = (
        t("matched_intervals")
        .query("domain=='SMD' and panel=='query' and width==0.5")
        .set_index("term")
    )
    stage = (
        t("stage_summary")
        .query(
            "domain=='SMD' and panel=='query' and width==0.5 and stage=='system' and component=='end'"
        )
        .set_index("field")
    )
    projections = (
        t("secant")
        .query("domain=='SMD' and panel=='query' and width==0.5 and component=='end'")
        .set_index("term")
    )
    for label, prefix in [
        ("旧末点 RMS", "old"),
        ("按 h 分配旧量", "projected"),
        ("按 h 分配同边参考", "anchor"),
        ("发送偏移 h·mean(ρ²δ)", "signed"),
        ("其中，被舍去的负部", "negative"),
        ("其中，保留的正部", "positive"),
        ("新局部量实际重算 RMS", "rms"),
    ]:
        term = "old" if prefix == "projected" else prefix
        u = terms.loc[term + ("_end" if term == "anchor" else "_gap_end")]
        if prefix == "old":
            pos, neg = stage.loc["old", ["case", "control"]]
        elif prefix in ("anchor", "projected"):
            name = "reference" if prefix == "anchor" else "old"
            pos, neg = projections.loc[name, ["case", "control"]]
        else:
            pos, neg = terms.loc[[prefix + "_case_end", prefix + "_normal_end"], "mean"]
        assert np.isclose(u["mean"], pos - neg, atol=1e-6)
        rows["SECANT"].append(
            row(
                label,
                f"{pos:.5f}".replace("-", "−"),
                f"{neg:.5f}".replace("-", "−"),
                signed(u["mean"], 5),
                f"[{u.lo:.5f}, {u.hi:.5f}]".replace("-", "−"),
            )
        )
    return {k: "\n".join(v) for k, v in rows.items()}
