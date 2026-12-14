"""Figures for the single normal-continuation x interval-scan experiment."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from .interval_relation_results import OUT

BLUE, ORANGE, TEAL, GRAY = "#24548b", "#ba4b23", "#00786e", "#63707e"
ORDER = [
    "frozen_official",
    "frozen_interval",
    "trained_official",
    "trained_interval",
    "regression_interval",
    "oracle_interval",
]
LABEL = [
    "Frozen · original",
    "Frozen · interval",
    "Continued · original",
    "Continued · interval",
    "Regression · interval",
    "Oracle · interval",
]


def draw(out):
    def load(name):
        t = pd.read_csv(out / f"{name}.csv")
        if "read" in t:
            t["arm"] = t.model + "_" + t.read
        return t

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#95aab9",
            "text.color": "#163147",
            "axes.labelcolor": "#193b50",
        }
    )

    def title(f, name, note):
        f.text(0.035, 0.916, name, weight="bold", fontsize=16)
        f.text(0.035, 0.837, note, fontsize=10, color=GRAY)

    def save(f, n):
        f.savefig(out / f"{n}.png", dpi=190, bbox_inches="tight", pad_inches=0.22)
        plt.close(f)

    df = load("curve")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.71, bottom=0.22, wspace=0.32)
    title(
        fig,
        "Learning from normal windows",
        "Normal validation only. The slope measures the response to a visible driver. Its generating value is 0.8.",
    )
    for ax, col, yname in zip(
        axes,
        ["risk", "visible_rmse", "gain"],
        ["Full-window MSE", "Visible receiver RMSE", "Driver slope"],
    ):
        for (seed, d), color in zip(df.groupby("seed"), [BLUE, TEAL, ORANGE]):
            g = d.groupby("step")[col].mean()
            ax.plot(g.index, g.values, color=color, label=str(seed), lw=1.7)
            sel = d.loc[d.selected, "step"].iloc[0]
            ax.plot(sel, g.loc[sel], "o", color=color)
        ax.set_title(yname, weight="bold", fontsize=11)
        ax.grid(axis="y", alpha=0.23)
        ax.set_xlabel("Update")
        ax.set_xticks([0, 2000, 4000])
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    save(fig, "learning")
    g = load("paired").query("direction=='both'")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2))
    fig.subplots_adjust(left=0.22, right=0.963, top=0.72, bottom=0.185, wspace=0.22)
    title(
        fig,
        "Does the weak shift survive the scan?",
        "Eight samples at ±0.35 innovation SD. Error bars are paired background intervals, conditional on calibration.",
    )
    y = np.arange(6)[::-1]
    for j, (ax, col) in enumerate(zip(axes, ["auc", "net"])):
        ax.axvline(0.5 if j == 0 else 0, color=GRAY, ls="--", lw=1)
        for i, (level, color) in enumerate([("receiver", ORANGE), ("system", BLUE)]):
            data = g[g.level == level].set_index("contrast").loc[ORDER]
            ax.errorbar(
                data[col],
                y + 0.105 - i * 0.21,
                xerr=data[col + "_hi"] - data[col],
                fmt="s" if i else "o",
                color=color,
                capsize=2.5,
                ms=5,
                label=["Known receiver", "System"][i],
            )
        ax.set_yticks(y, LABEL if j == 0 else [""] * 6)
        ax.set_title(
            ["ROC-AUC", "Detection rate minus false positive rate"][j],
            fontsize=11,
            weight="bold",
        )
        ax.axhline(1.5, color=GRAY, lw=0.6)
        if j:
            ax.xaxis.set_major_formatter(PercentFormatter(1, 2))
        ax.grid(axis="y", alpha=0.18)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=2
    )
    save(fig, "four_cells")
    g = load("noise").query("direction=='both' and level=='system'")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    fig.subplots_adjust(left=0.22, right=0.97, top=0.72, bottom=0.17, wspace=0.14)
    title(
        fig,
        "A single threshold across different backgrounds",
        "The same normal-calibration threshold is used for both noise levels within each method and run.",
    )
    for j, (ax, sg) in enumerate(zip(axes, [0.04, 0.4])):
        d = g[g.sigma == sg].set_index("arm").loc[ORDER]
        ax.hlines(y, d.fpr, d.tpr, color="#b3bec3", lw=2)
        ax.scatter(d.fpr, y, marker="s", s=60, color=GRAY, label="False positives")
        ax.scatter(d.tpr, y, s=23, color=ORANGE, label="Detections")
        ax.set_xticks(np.arange(0, 0.13, 0.025))
        ax.set_xlim(-0.003, max(0.12, g.tpr.max() + 0.005))
        ax.set_title(f"Innovation SD {sg}", weight="bold")
        ax.axvline(0.05, color=TEAL, lw=0.9, ls="--")
        ax.set_yticks(y, LABEL if j == 0 else [""] * 6)
        ax.xaxis.set_major_formatter(PercentFormatter(1, 1))
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=2
    )
    save(fig, "background")
    d = load("sensitivity").query("direction=='both' and level=='system'")
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.4))
    fig.subplots_adjust(
        left=0.08, right=0.98, top=0.84, bottom=0.085, hspace=0.43, wspace=0.14
    )
    fig.text(
        0.032,
        0.947,
        "Two-sided system ROC-AUC across strengths and durations",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.032,
        0.9,
        "Same backgrounds, direction-balanced. Outlines mark the primary test. All panels use the same scale.",
        color=GRAY,
    )
    vmin = min(0.498, d.auc.min())
    vmax = d.auc.max()
    for j, (ax, arm) in enumerate(zip(axes.ravel(), ORDER)):
        g = d[d.arm == arm].pivot(index="strength", columns="length", values="auc")
        ax.imshow(
            g.values, origin="lower", aspect="auto", cmap="Blues", vmin=vmin, vmax=vmax
        )
        ax.set_xticks(range(6), g.columns)
        ax.set_yticks(range(6), g.index if not j % 3 else [""] * 6)
        if j >= 3:
            ax.set_xlabel("Duration (samples)")
        if not j % 3:
            ax.set_ylabel("Shift (innovation SD)")
        ax.set_title(LABEL[j], weight="bold", fontsize=11)
        ax.add_patch(plt.Rectangle((2.5, 1.5), 1, 1, fill=False, ec=ORANGE, lw=2))
        for row, col in np.ndindex((6, 6)):
            value = g.values[row, col]
            ax.text(
                col,
                row,
                f"{value:.4f}",
                ha="center",
                va="center",
                fontsize=8.4,
                color="white" if value > vmin + 0.58 * (vmax - vmin) else "#12283a",
            )
    save(fig, "grid")
    loc = load("localization")
    clean = loc[loc.case == "clean"].groupby("model").mean(numeric_only=True)
    alerts = (
        loc[loc.case == "clean"]
        .groupby("model")[["exceedances", "driver_exceedances"]]
        .sum()
    )
    ranks = loc[loc.case != "clean"].groupby("model").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.7))
    fig.subplots_adjust(left=0.125, right=0.966, bottom=0.23, top=0.72, wspace=0.23)
    title(
        fig,
        "Why a better local predictor can lose at system level",
        "Generator roles are used only after scoring. Four of eight channels are drivers. Only one follower is edited.",
    )
    idx = ["frozen", "trained", "regression", "oracle"]
    y = np.arange(4)[::-1]
    for j, (ax, metrics, labels) in enumerate(
        zip(
            axes,
            [
                (clean.driver_sd, clean.follower_sd),
                (clean.driver_wins, alerts.driver_exceedances / alerts.exceedances),
                (clean.recipient_wins, ranks.recipient_wins),
            ],
            [
                ("Driver", "Follower"),
                ("All clean", "Clean alarms"),
                ("Clean", "Edited"),
            ],
        )
    ):
        for i, (m, color) in enumerate(zip(metrics, [BLUE, ORANGE])):
            ax.barh(y + 0.15 - i * 0.3, m.loc[idx], 0.26, color=color, label=labels[i])
        ax.set_yticks(
            y, ["Frozen", "Continued", "Regression", "Oracle"] if j == 0 else [""] * 4
        )
        ax.set_title(
            [
                "SD of scaled 8-point sum",
                "Driver wins scan",
                "Edited channel wins scan",
            ][j],
            fontsize=11,
            weight="bold",
        )
        if j:
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.set_xlim(0, 1.03 if j == 1 else 0.135)
            ax.axvline(0.5 if j == 1 else 0.125, color=GRAY, ls="--", lw=0.9)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, -0.37),
            ncol=2,
            frameon=False,
            fontsize=9,
        )
    save(fig, "localization")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    draw(parser.parse_args().out)
