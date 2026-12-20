"""Regenerate all figures from aggregate tables. Run after audit --derive."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from .plan import C, D, T
from .audit import table, R, A, MEAN

blue, red, green, ink = "#1D6491", "#B54822", "#007765", "#193248"
mpl.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#ced9df",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.color": ink,
        "ytick.color": ink,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
out = R / "figures"


def finish(fig, name, title, caption):
    fig.text(0.02, 0.975, title, va="top", size=15, weight="bold")
    fig.text(0.02, 0.018, caption, va="bottom", size=9)
    for ext in ("pdf", "png"):
        fig.savefig(
            out / (name + "." + ext),
            dpi=210,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.12,
        )
    plt.close(fig)


def units():
    x = table("unit_AP")
    fig, axes = plt.subplots(1, 2, figsize=(10, 10.2))
    fig.subplots_adjust(wspace=0.55, top=0.875, bottom=0.108, left=0.16, right=0.97)
    for d, ax in zip(["SMD", "SKAB"], axes):
        u = x[x.domain == d]

        def delta(seed, model):
            z = u[u.seed == seed].set_index("file")
            return z[model] - z[C]

        y = delta(MEAN, T).sort_values()
        pos = np.arange(len(y))
        ax.axvline(0, color=ink, lw=1)
        ax.hlines(
            pos,
            delta("2026", T)[y.index],
            delta("2027", T)[y.index],
            lw=2.4,
            color="#c7d5dd",
            label="Range across the two seeds",
        )
        ax.scatter(
            delta(MEAN, A)[y.index],
            pos + 0.21,
            s=32,
            facecolor="white",
            edgecolor=blue,
            marker="s",
            label=A,
            zorder=3,
        )
        ax.scatter(y, pos, s=23, color=red, marker="o", label=T, zorder=4)
        ax.set_yticks(pos, [s.replace(".csv", "") for s in y.index], fontsize=8)
        ax.set_ylim(-0.7, len(pos) - 0.3)
        ax.grid(axis="x", lw=0.4, alpha=0.4)
        ax.set_xlabel("AP difference from C")
        ax.set_title(
            f"{d}    {(y > 0).sum()} of {len(y)} gains with {T}",
            loc="left",
            weight="bold",
            fontsize=11,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.01, 0.947),
        loc="upper left",
    )
    finish(
        fig,
        "units",
        "Real detection by machine and file",
        "Gains use mean AP differences above zero for 2026 and 2027. C = Original.off. Axes use different scales.\nGrey lines span the two Adaptive.11 differences. Squares are offset vertically for visibility.",
    )


def phases():
    z = table("contributions")
    z = z[
        z.seed.isin(["2026", "2027"])
        & z.phase.isin(["normal", "high_C", "onset", "middle", "after192", "recovery"])
    ]
    names = ["part.p", "part.O", "part.J", "part.V", "delta." + T]
    stages = ["normal", "high_C", "onset", "middle", "after192", "recovery"]
    labels = ["Normal", "High C", "Onset", "Middle", "Late", "Recovery"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.18, top=0.81, hspace=0.35, wspace=0.12
    )
    for ax, d in zip(axes.flat, ["PSM", "SWAT", "SMD", "SKAB"]):
        x = z[z.domain == d]
        q = (
            x[names]
            .mul(x.n, axis=0)
            .groupby([x.seed, x.phase])
            .sum()
            .div(x.groupby(["seed", "phase"]).n.sum(), axis=0)
            .groupby("phase")
            .mean()
            .reindex(stages)
        )
        ax.axhline(0, color=ink, lw=0.8)
        pos = np.arange(len(stages))
        for j, (col, color, legend) in enumerate(
            zip(
                names,
                [blue, "#72B6D2", green, "#AA79A5", red],
                ["Prototype", "Own", "Joint", "Continuous", "H1"],
            )
        ):
            ax.bar(pos + 0.15 * (j - 2), q[col], 0.14, color=color, label=legend)
        ax.scatter(
            pos,
            q.sum(1, min_count=5),
            s=24,
            marker="D",
            color=ink,
            label="Total",
            zorder=4,
        )
        ax.set_title(d, loc="left", weight="bold", size=11)
        ax.set_xticks(pos, labels, fontsize=9)
        ax.grid(axis="y", lw=0.45, alpha=0.4)
        if d in ("PSM", "SMD"):
            ax.set_ylabel("Logit change from C")
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        ncol=6,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.932),
        frameon=False,
    )
    finish(
        fig,
        "phases",
        "How the gate and local head change the score",
        "Diamonds sum all five terms. Endpoint-weighted means within each domain are averaged over 2026 and 2027. Counts appear in contributions.csv.\nHigh C denotes the top 5% of normals per record.\nOnset covers offsets 0–31, middle 32–191, late 192 onward. Recovery ends at 192 points or the next event. Empty groups have no marker.",
    )


def mechanism():
    z = table("mechanisms")
    z = z[(z.seed == MEAN) & (z.path == "raw")]
    models = ["Z0", C, D, "Fixed.off", "Fixed.11", "Global.11", A, T]
    y = np.arange(len(models))[::-1]

    def series(task, col, direction="both"):
        return (
            z[(z.task == task) & (z.direction == direction)]
            .set_index("model")
            .loc[models, col]
            .to_numpy()
        )

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.1))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.75, bottom=0.24, wspace=0.24)
    ax, b = axes
    for axis in axes:
        axis.set_ylim(-0.6, len(models) - 0.4)
        axis.grid(axis="x", lw=0.5, alpha=0.5)
        axis.axhspan(-0.46, 0.46, color="#eff4f5", zorder=-1)
    ax.set_yticks(y, models)
    b.set_yticks(y, [])
    for j, (key, mark, color, tag) in enumerate(
        [("fpr5", "s", blue, "Actual FPR"), ("tpr_at", "o", red, "TPR")]
    ):
        v = series("fresh8", key)
        ax.scatter(v, y + 0.08 * (j * 2 - 1), color=color, marker=mark, label=tag)
        if key == "tpr_at":
            for i, value in enumerate(v):
                ax.text(value + 0.002, y[i], f"{value:.2%}", va="center", size=8)
    ax.set_xlim(0, max(0.075, v.max() * 1.32))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Fraction above the empirical cutoff")
    ax.set_title("Weak shift, ±0.35σ for 8 points", loc="left", size=11, weight="bold")
    for i, (direction, mark, color) in enumerate(
        [("hEL", "^", green), ("both", "o", red), ("hLE", "v", blue)]
    ):
        b.scatter(
            series("timing_fresh", "auc", direction),
            y + (i - 1) * 0.18,
            color=color,
            marker=mark,
            label="Pooled" if direction == "both" else direction,
        )
    b.set_title("Bidirectional response timing", loc="left", size=11, weight="bold")
    b.set_xlabel("AUC on the new panel")
    for axis in axes:
        axis.legend(
            frameon=False,
            ncol=3,
            bbox_to_anchor=(0, 1.09),
            loc="lower left",
            fontsize=9,
            columnspacing=1,
            handletextpad=0.3,
        )
    finish(
        fig,
        "control",
        "Weak changes and timing errors under one scoring rule",
        "Each row uses the same model on both panels. Means cover 2026 and 2027. Left, ≤102 of 2,048 normals per stratum trigger alarms\nfor the empirical comparison with 24,576 edits. Right, AUC uses no cutoff. hEL compares EL with LL, hLE compares LE with EE.\nE and L denote early and late sender or receiver timing. Three batches of 96 drives are shared across six strata.",
    )


def main():
    out.mkdir(exist_ok=True)
    units()
    phases()
    mechanism()


if __name__ == "__main__":
    main()
