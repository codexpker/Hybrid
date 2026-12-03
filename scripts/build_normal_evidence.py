"""Build publication and paired tables from full precision endpoint metrics."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/experiments"
OUT = DOC / "normal_evidence"
M = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
SD = [m + "_sd" for m in M]
DOMAIN = ["PSM", "SWAT", "SMD"]


def summarize(x):
    rows = []
    for (domain, name), g in x.groupby(["domain", "name"]):
        counts = g.groupby("seed").task.nunique()
        per = g.groupby("seed")[M].mean()
        assert len(per) == 3 and counts.nunique() == 1 and len(g) == counts.sum()
        rows.append(
            dict(
                domain=domain,
                model=name,
                entities=counts.iloc[0],
                seeds=len(per),
                **per.mean().to_dict(),
                **per.std(ddof=1).add_suffix("_sd").to_dict(),
            )
        )
    return pd.DataFrame(rows)


def formatted(t):
    nice = t.drop(columns=M + SD).copy()
    for m in M:
        nice[m] = [
            f"{x:.4f} ± {s:.4f}" if pd.notna(s) else f"{x:.4f}"
            for x, s in zip(t[m], t[m + "_sd"])
        ]
    return nice


def main():
    df = pd.read_csv(OUT / "published_entity.csv")
    df["domain"] = np.where(df.task.str.startswith("machine"), "SMD", df.task)
    eligible = set(df.loc[df.name.eq("F"), "task"])
    assert len(eligible) == 12
    eligible_ref = set(
        pd.read_csv(DOC / "receiver_response_gap/support_eligibility.csv")
        .query("F=='available'")
        .task
    )
    assert eligible == eligible_ref | {"PSM", "SWAT"}
    assert not df.duplicated(["task", "name", "seed", "panel"]).any()
    formal = df[df.variant.eq("normal_evidence")]
    before = pd.read_csv(DOC / "trajectory_recovery/table1.csv")
    base = before[~before.model.isin(["no_peer", "joint_previous"])].replace(
        {"model": {"Z": "archived_local_ratio_Z"}}
    )
    real = (
        summarize(formal[formal.panel.eq("public")])
        .assign(
            rights="Normal TEP + HAI / existing target scaler",
            availability="Eight-point block end",
        )
        .replace({"model": {"Z": "protected_joint_NLL_Z"}})
    )
    pub = pd.concat([real, base], ignore_index=True)[base.columns]
    ablations = summarize(
        df[(df.panel == "public") & df.variant.eq("frozen_components")]
    ).assign(
        rights="Frozen source parent / target scaler",
        availability="Eight-point block end",
    )
    ablations["model"] = ablations.model.map(
        {
            "ratio": "local ratio, FP64 diagnostic",
            "energy": "posterior total energy",
            "nll": "joint NLL, FP64 diagnostic",
        }
    )
    q = formal[formal.panel.eq("query")]
    pairs = []
    transfer = []
    per_device = []
    for scope, raw, n in [
        ("all", q[q.name.isin(["Z", "U", "replay"])], 28),
        ("support eligible", q[q.task.isin(eligible)], 10),
    ]:
        tab = summarize(raw).assign(cohort=scope)
        assert (tab[tab.domain.eq("SMD")].entities == n).all()
        tab["rights"] = tab.model.map(
            {
                "U": "Mixed U-FIT + source replay",
                "replay": "Mixed U-FIT + source replay",
                "Z": "Frozen source",
                "F": "One event + normal support + replay",
                "random_F": "Random network + same support/replay",
                "normal_support": "Normal support + replay",
            }
        )
        transfer.append(tab)
        comparisons = [("U", "Z"), ("replay", "Z"), ("U", "replay")]
        if scope == "support eligible":
            comparisons += [
                ("F", "Z"),
                ("normal_support", "Z"),
                ("F", "normal_support"),
                ("F", "random_F"),
            ]
        for a, b in comparisons:
            idx = ["domain", "task", "seed", "panel", "start", "stop", "positives"]
            difference = (
                raw[raw.name.eq(a)].set_index(idx)[M]
                - raw[raw.name.eq(b)].set_index(idx)[M]
            ).reset_index()
            assert not difference[M].isna().any().any()
            difference["name"] = a + " minus " + b
            difference["cohort"] = scope
            pairs.append(summarize(difference).assign(cohort=scope))
            per_device.append(difference)
    long = pd.concat(per_device, ignore_index=True)
    long.to_csv(OUT / "paired_entity.csv", index=False)
    s = long[long.domain.eq("SMD")].groupby(["cohort", "name", "task"]).AP.mean()
    stats = []
    for (cohort, name), a in s.groupby(level=[0, 1]):
        pos = a.clip(lower=0)
        stats.append(
            dict(
                cohort=cohort,
                contrast=name,
                entities=len(a),
                mean=a.mean(),
                median=a.median(),
                wins=(a > 0).sum(),
                ties=(a == 0).sum(),
                losses=(a < 0).sum(),
                largest_gain_share=pos.max() / pos.sum() if pos.sum() else np.nan,
            )
        )
    pd.DataFrame(stats).to_csv(OUT / "smd_dispersion.csv", index=False)
    tabs = [
        ("table1", pub),
        ("table2", pd.concat(transfer)),
        ("table3", ablations),
        ("paired", pd.concat(pairs)),
    ]
    text = [
        "# Absolute and paired results",
        "",
        "SMD metrics average machines within seed. Sample standard deviations describe three matched model seeds. External single runs have no seed SD. F is unavailable for 18 SMD machines. The support-eligible panel includes its own Z and U. All scores use raw metric units.",
        "",
    ]
    latex = []
    for name, t in tabs:
        t = t.sort_values(["domain", "model"])
        t.to_csv(OUT / (name + ".csv"), index=False)
        nice = formatted(t)
        text.extend(["## " + name, "", nice.to_markdown(index=False), ""])
        latex.append(nice.to_latex(index=False, escape=True))
    p = pd.read_csv(OUT / "mechanism.csv")
    dims = ["family", "contrast", "end", "bank", "score"]
    vals = (
        p.groupby(dims + ["seed"])
        .auc.mean()
        .groupby(level=list(range(len(dims))))
        .agg(["mean", "std"])
        .reset_index()
    )
    vals.to_csv(OUT / "mechanism_summary.csv", index=False)
    text += [
        "## System mechanisms",
        "",
        "Six lag/noise cells have equal weight within seed. Platform endpoints use their own contrasts. Higher scores for lawful versus clean indicate sensitivity to the lawful change.",
        "",
        vals.round(4).to_markdown(index=False),
    ]
    latex.append(vals.round(4).to_latex(index=False, escape=True))
    (OUT / "TABLES.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    (OUT / "tables.tex").write_text("\n\n".join(latex), encoding="utf-8")
    audit = pd.read_csv(OUT / "target_gradients.csv")
    audit["domain"] = audit.task.where(~audit.task.str.startswith("machine"), "SMD")
    features = [
        "weight_min",
        "weight_mean",
        "effective_n",
        "unweighted_gradient_norm",
        "weighted_gradient_norm",
        "upper_quartile_raw_grad_mass",
        "upper_quartile_weighted_grad_mass",
    ]
    audit.groupby(["domain", "mode"])[features].mean().to_csv(
        OUT / "gradient_summary.csv"
    )
    plot(pub, vals)


def plot(pub, vals):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, marker in [
        ("archived_local_ratio_Z", "o"),
        ("protected_joint_NLL_Z", "s"),
        ("receiver_reference", "^"),
    ]:
        a = pub[pub.model.eq(name)].set_index("domain").loc[DOMAIN]
        axs[0].errorbar(
            range(3),
            a.AP,
            yerr=a.AP_sd,
            fmt=marker,
            capsize=3,
            label=name.replace("_", " "),
        )
    axs[0].set_xticks(range(3), ["PSM", "SWaT", "SMD"])
    axs[0].set_ylabel("Public AP")
    axs[0].legend(fontsize=8)
    cond = [
        ("delay-propagated", 191),
        ("violation-propagated", 191),
        ("propagated-clean", 191),
        ("weak-clean", 191),
    ]
    for name, mk in [("ratio", "o"), ("nll", "s"), ("energy", "^")]:
        a = (
            vals[(vals.bank == "new_draw") & (vals.score == name)]
            .set_index(["contrast", "end"])
            .loc[cond]
        )
        axs[1].errorbar(
            range(4), a["mean"], yerr=a["std"], fmt=mk, capsize=3, label=name
        )
    axs[1].axhline(0.5, linewidth=0.7, color="grey")
    axs[1].set_xticks(
        range(4),
        [
            "Delay vs\nlawful",
            "Violation vs\nlawful",
            "Lawful vs\nclean",
            "Weak vs\nclean",
        ],
    )
    axs[1].set_ylabel("System ROC-AUC")
    axs[1].legend(fontsize=8)
    fig.savefig(OUT / "normal_evidence.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
