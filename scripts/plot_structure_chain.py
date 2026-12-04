"""Show where the directional information is lost and what normal training changes."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "docs/experiments/structured_innovation"


def main():
    chain = (
        pd.read_csv(OUT / "chain.csv")
        .query("bank=='archived'")
        .groupby(["law", "contrast", "stat"])
        .auc.mean()
    )
    learn = (
        pd.read_csv(OUT / "learning_intervention.csv")
        .query("bank=='archived'")
        .groupby(["state", "contrast"])
        .system.mean()
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.1), layout="constrained")
    for row, (contrast, title) in enumerate(
        (
            ("weak", "Eight-point 0.35σ shift"),
            ("delay", "Extra delay versus lawful propagation"),
        )
    ):
        ax = axes[row, 0]
        for j, (law, label, col) in enumerate(
            (
                ("generator", "Generating law", "#126881"),
                ("network", "Frozen peer model", "#a04928"),
            )
        ):
            y = [
                chain[law, contrast, k]
                for k in (
                    "local_nll",
                    "local_direction",
                    "system_nll",
                    "system_direction",
                )
            ]
            ax.scatter(np.arange(4) + 0.09 * (j - 0.5), y, label=label, color=col, s=32)
        ax.set_xticks(
            range(4),
            [
                "Known site\nNLL",
                "Known site\ndirection",
                "System\nNLL",
                "System\ndirection",
            ],
        )
        ax.set_ylabel("AUC")
        ax.set_title(title)
        ax = axes[row, 1]
        names = ["analytic", "learned_mean", "learned_precision", "selected"]
        y = [learn[n, contrast] for n in names]
        ax.plot(range(4), y, "o", ms=7, color="#2e7351")
        ax.set_xticks(
            range(4),
            [
                "Before source\ncorrection",
                "Only fitted\nmean",
                "Only fitted\nprecision",
                "Both fitted",
            ],
        )
        ax.set_title("Revised system score, fixed training trajectory")
        for ax in axes[row]:
            ax.axhline(0.5, ls=":", color="#555", lw=0.8)
            ax.set_ylim(0.45, 1.02)
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(frameon=False, loc="upper right", fontsize=8)
    fig.savefig(OUT / "detection_chain.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
