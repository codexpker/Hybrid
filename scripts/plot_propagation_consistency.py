"""Show frozen readout attribution and matched source learning on original mechanisms."""

from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "docs/experiments/propagation_consistency"
a = pd.read_csv(OUT / "attribution.csv").query("panel=='public'")
b = pd.read_csv(OUT / "revision.csv").query("panel=='public'")
m = pd.read_csv(OUT / "mechanism.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
domains = ["PSM", "SWAT", "SMD"]
x = np.arange(3)
for j, (name, label) in enumerate(
    [
        ("exact_parent_nll", "Working parent NLL"),
        ("exact_parent_direction", "Parent, directional test"),
        ("complete_direction", "Prior propagation + test"),
    ]
):
    t = a[a.name == name].set_index("domain")
    ax[0].bar(
        x + (j - 1.5) * 0.18, [t.loc[d, "AP"] for d in domains], 0.18, label=label
    )
t = b[b.name == "candidate_direction"].set_index("domain")
ax[0].bar(
    x + 1.5 * 0.18,
    [t.loc[d, "AP"] for d in domains],
    0.18,
    label="Consistent residual increment",
)
ax[0].set(
    xticks=x, xticklabels=["PSM", "SWaT", "SMD (28)"], ylabel="Public AP", ylim=(0, 1)
)
ax[0].legend(fontsize=8, loc="upper left")
for j, (name, label) in enumerate(
    [
        ("parent_readout", "Parent, directional test"),
        ("analytic", "Increment before source fit"),
        ("candidate", "Selected source fit"),
    ]
):
    vals = m.query("bank=='archived' and stat=='system' and tag==@name").set_index(
        "contrast"
    )
    ax[1].bar(
        np.arange(2) + (j - 1) * 0.23,
        [vals.loc[d, "mean"] for d in ["delay-propagated", "weak-clean"]],
        0.23,
        label=label,
    )
ax[1].set(
    xticks=[0, 1],
    xticklabels=["Extra delay / legal propagation", "8-point 0.35σ / clean"],
    ylabel="System ROC-AUC",
    ylim=(0, 1),
)
ax[1].axhline(0.5, color="gray", ls="--", lw=0.8)
ax[1].legend(fontsize=8, loc="lower left")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "consistency.png", dpi=180)
