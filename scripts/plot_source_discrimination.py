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
