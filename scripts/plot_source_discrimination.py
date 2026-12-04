"""Show absolute performance and every SMD retention difference for the fixed seed."""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parents[1] / "docs/experiments/source_discrimination"
t = pd.read_csv(D / "table1_public.csv")
p = pd.read_csv(D / "paired_entity.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
domains = ["PSM", "SWAT", "SMD"]
x = np.arange(3)
for j, arm in enumerate(("A", "B", "G")):
    v = t[t.arm == arm].set_index("domain")
    ax[0].bar(
        x + (j - 1) * 0.23,
        [v.loc[d, "AP"] for d in domains],
        0.23,
        label={"A": "Normal source", "B": "Relation pairs", "G": "Generic pairs"}[arm],
    )
ax[0].set(
    xticks=x, xticklabels=["PSM", "SWaT", "SMD (28)"], ylabel="Public AP", ylim=(0, 1)
)
ax[0].legend(fontsize=8)
for arm, mark in (("A", "o"), ("B", "x"), ("G", "+")):
    d = p[
        (p.domain == "SMD") & (p.contrast == arm + " retention minus ordinary")
    ].sort_values("task")
    ax[1].plot(np.arange(len(d)), d.AP, marker=mark, ms=4, lw=0.8, label=arm)
ax[1].set(
    xticks=np.arange(28),
    xticklabels=d.task.str.replace("machine-", ""),
    ylabel="QUERY AP difference",
    xlabel="Every SMD machine, one matched seed",
)
ax[1].tick_params(axis="x", labelrotation=90, labelsize=7)
ax[1].axhline(0, color="gray", ls="--", lw=0.8)
ax[1].legend(title="Retained vs ordinary U", fontsize=8, title_fontsize=8)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(D / "learning_effects.png", dpi=180)
# Learning-dose supplement, with no new target result or deployed readout.
dd = D / "dose"
if (dd / "source_validation.csv").exists():
    s = pd.read_csv(dd / "source_validation.csv")
    states = ["initial", "A_880", "B_880", "P_880", "C_880"]
    labels = ["Parent", "Normal A", "Old dose B", "Pair only P", "Calibrated C"]
    fg, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ix = np.arange(len(states))
    for domain, color in (("TEP", "#3366aa"), ("HAI", "#bb6633")):
        for role, style in (("fit", "--"), ("select", "-")):
            u = (
                s[(s.domain == domain) & (s.role == role)]
                .set_index("state")
                .loc[states]
            )
            axes[0, 0].plot(
                ix,
                u.paired_win,
                style,
                marker="o",
                color=color,
                label=domain + " " + role.upper(),
            )
        n = (
            s[(s.domain == domain) & (s.role == "select")]
            .set_index("state")
            .loc[states]
        )
        axes[0, 1].plot(ix, n.normal_score_mean, marker="o", color=color, label=domain)
    axes[0, 0].set(
        ylabel="Paired system-score win rate",
        ylim=(0.5, 1),
        title="Fixed source pairs: FIT and separate SELECT",
    )
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(
        ylabel="Normal SELECT NLL (nats / dimension)",
        title="Normal-modeling cost at matched step 880",
    )
    axes[0, 1].legend(fontsize=8)
    for a in axes[0]:
        a.set_xticks(ix, labels, rotation=18, ha="right")
    z = pd.read_csv(dd / "interventions.csv")
    z = z[(z.arm == "C") & (z.group == "all")]
    for update, color in (("old_dose", "#777777"), ("calibrated", "#883399")):
        u = z[z["update"] == update].sort_values("attempt")
        axes[1, 0].plot(
            u.attempt,
            100 * u.relative_update_difference,
            marker="o",
            color=color,
            label="0.1" if update == "old_dose" else "Frozen calibrated dose",
        )
    axes[1, 0].set(
        yscale="log",
        xlabel="Actual C optimizer state before attempt",
        ylabel="Update difference / normal update (%)",
        title="Same Adam moments and batches; cloned updates",
    )
    axes[1, 0].legend(fontsize=8)
    m = pd.read_csv(dd / "mechanism.csv")
    m = m[
        (m.bank == "archived")
        & (m.stat == "score")
        & (m.contrast == "delay-propagated")
    ]
    for name, label in zip(states, labels):
        u = m[m.state == name].sort_values(["lag", "noise"])
        axes[1, 1].plot(np.arange(len(u)), u.auc, marker="o", label=label)
    axes[1, 1].set_xticks(
        np.arange(6), ["4/.04", "4/.4", "8/.04", "8/.4", "16/.04", "16/.4"]
    )
    axes[1, 1].set(
        ylabel="System delay AUC",
        xlabel="Physical lag / noise",
        title="Original delay versus legal propagation",
    )
    axes[1, 1].axhline(0.5, color="gray", ls="--", lw=0.8)
    axes[1, 1].legend(fontsize=7, ncol=2)
    for a in axes.flat:
        a.spines[["top", "right"]].set_visible(False)
    fg.savefig(D / "dose_learning.png", dpi=180)
# Same C880 and QUERY axes; source-only S is not relabeled as target adaptation.
cd = D / "c880"
if (cd / "entity.csv").exists():
    c = pd.read_csv(cd / "entity.csv")
    c["domain"] = c.task.where(~c.task.str.startswith("machine-"), "SMD")
    q = c[c.panel == "query"].groupby(["domain", "name"]).AP.mean()
    fg, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    colors = ["#666666", "#3377aa", "#aa3377", "#cc8833"]
    for ax, domain in zip(axes, ["PSM", "SWAT", "SMD"]):
        values = [q.loc[domain, n] for n in ("Z", "ordinary", "retain", "S")]
        ax.bar(np.arange(4), values, color=colors)
        ax.set_xticks(
            np.arange(4),
            ["C Z", "Ordinary U", "Retained U", "Source S"],
            rotation=22,
            ha="right",
        )
        ax.set(
            title={"SWAT": "SWaT", "SMD": "SMD (all 28)"}.get(domain, domain),
            ylabel="QUERY AP",
            ylim=(0, 1),
        )
        for j, v in enumerate(values):
            ax.text(j, v + 0.014, f"{v:.4f}", ha="center", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fg.suptitle("One fixed source checkpoint and seed; S has no target training")
    fg.savefig(D / "c880_query.png", dpi=180)
    pairs = pd.read_csv(D / "c880_paired_entity.csv")
    s = pairs[(pairs.domain == "SMD") & (pairs.panel == "query")]
    fg, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    for label, mark in [
        ("C retain minus C Z", "o"),
        ("C retain minus C ordinary", "x"),
        ("C retain minus S", "+"),
    ]:
        z = s[s.contrast == label].sort_values("task")
        ax.plot(np.arange(28), z.AP, marker=mark, lw=0.9, label=label)
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_xticks(
        np.arange(28), z.task.str.replace("machine-", ""), rotation=90, fontsize=8
    )
    ax.set(
        ylabel="Paired QUERY AP difference",
        xlabel="Every SMD machine; not independent training seeds",
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fg.savefig(D / "c880_smd_pairs.png", dpi=180)
    mech = pd.read_csv(D / "c880_mechanism_summary.csv")
    mech = mech[
        (mech.bank == "archived")
        & (mech.stat == "score")
        & (mech.contrast == "delay-propagated")
    ]
    fg, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    base = mech[(mech.target_group == "shared")].set_index("mode").auc
    x = np.arange(3)
    for j, mode in enumerate(("ordinary", "retain")):
        y = [
            mech[(mech.target_group == dom) & (mech["mode"] == mode)].auc.iloc[0]
            for dom in ("PSM", "SWAT", "SMD")
        ]
        ax.bar(x + (j - 0.5) * 0.28, y, 0.28, label=mode + " U", color=colors[j + 1])
    ax.axhline(base["Z"], color=colors[0], ls="--", label="C Z, shared source")
    ax.axhline(base["S"], color=colors[3], ls=":", label="S, measured once")
    ax.set(
        xticks=x,
        xticklabels=["PSM-adapted", "SWaT-adapted", "SMD-adapted (28)"],
        ylabel="Original-bank system delay AUC",
        ylim=(0, 1),
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fg.savefig(D / "c880_mechanism.png", dpi=180)
