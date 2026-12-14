"""Diagnostics, visibility checks and figures using existing banks only."""

from .conditional_gap_results import OUT, STRATA, SHA, SCORES
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def check(root, out):
    rec = pd.read_csv(out / "records.csv")
    masks = np.load(root / "2025/masks.npy")
    rates = []
    isolation = []
    gain = []
    for k, (lag, sigma) in enumerate(STRATA):
        ids = rec.query("stratum==@k and role=='clean'").channel_4.to_numpy()
        ix = np.arange(len(ids))
        oracle = root / "oracle"
        with np.load(oracle / f"{k}_clean.npz") as data:
            v = data["visible"][ix, :, ids, :]
            x = data["mu"][ix, :, ids, :].astype(float) / 0.8
        for span in (1, 8, 192):
            for m, mask in enumerate(masks):
                t = np.arange(192 - span, 192)
                b = mask[:, t // 16]
                a = mask[:, np.maximum(0, t - lag) // 16]
                expected = (
                    (b[:, None, :] != a[None, :, :])
                    & (~np.eye(8, dtype=bool)[:, :, None])
                    & (t >= lag)
                ).sum() / (56 * span)
                rates.append(
                    [
                        lag,
                        sigma,
                        m,
                        span,
                        expected,
                        v[:, m, -span:].mean(),
                        (t < lag).mean(),
                    ]
                )
        for seed in SHA:

            def pred(role):
                with np.load(root / str(seed) / f"{k}_{role}.npz") as data:
                    return data["pred"][ix, :, ids, :].astype(float)

            y = pred("clean")
            delta = abs(y[..., -16:] - pred("weak")[..., -16:]).max()
            isolation.append([lag, sigma, seed, delta])
            assert delta <= 1e-6
            for span in (1, 8, 192):
                w = v[:, :, -span:]
                a = x[:, :, -span:]
                b = y[:, :, -span:]
                dx = (a - a[w].mean()) * w
                dy = (b - b[w].mean()) * w
                slope = (dx * dy).sum() / (dx**2).sum()
                # Cluster by trajectory across masks and time points.
                infl = (dx * (dy - slope * dx)).sum((1, 2)) / (dx**2).sum()
                se = np.sqrt(len(ix) / (len(ix) - 1) * (infl**2).sum())
                gain.append(
                    [
                        seed,
                        lag,
                        sigma,
                        span,
                        slope,
                        se,
                        slope - 1.96 * se,
                        slope + 1.96 * se,
                    ]
                )
    pd.DataFrame(
        gain,
        columns=["seed", "lag", "sigma", "span", "slope", "cluster_se", "lo", "hi"],
    ).to_csv(out / "gain.csv", index=False)
    pd.DataFrame(
        isolation, columns=["lag", "sigma", "seed", "max_hidden_patch_change"]
    ).to_csv(out / "isolation.csv", index=False)
    pd.DataFrame(
        rates,
        columns=["lag", "sigma", "mask", "span", "expected", "observed", "outside"],
    ).to_csv(out / "visibility.csv", index=False)


def plot(out):
    e = pd.read_csv(out / "errors.csv")
    s = pd.read_csv(out / "summary.csv")
    ci = pd.read_csv(out / "paired.csv")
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
    blue, orange, gray = "#21567f", "#c14f21", "#56717e"

    def heading(f, title, note):
        f.text(0.035, 0.92, title, fontsize=16, weight="bold")
        f.text(0.035, 0.855, note, color=gray)

    def save(f, name):
        f.savefig(out / (name + ".png"), dpi=190, facecolor="white")
        plt.close(f)

    f, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    f.subplots_adjust(left=0.08, right=0.98, top=0.73, bottom=0.19, wspace=0.10)
    heading(
        f,
        "The prediction gap depends on driver visibility",
        "Normal receiver RMSE at the last sample. Bars average lags and runs. Black ticks mark the Gaussian reference.",
    )
    for j, cond in enumerate(["visible", "missing"]):
        ax = axes[j]
        g = (
            e.query('span==1 and mask=="all" and condition==@cond')
            .groupby(["sigma", "predictor"])
            .mean(numeric_only=True)
        )
        for i, (pred, color) in enumerate([("model", blue), ("oracle", orange)]):
            p = g.xs(pred, level="predictor")
            x = np.arange(2) + 0.34 * (i - 0.5)
            ax.bar(x, p.rmse, 0.30, color=color, label=["Frozen model", "Oracle"][i])
            for xx, y in zip(x, p.rmse):
                ax.text(xx, y + 0.025, f"{y:.3f}", ha="center")
            if i:
                ax.hlines(p.theory_rmse, x - 0.17, x + 0.17, color="black", lw=2)
        ax.set_xticks([0, 1], ["Noise SD 0.04", "Noise SD 0.40"])
        ax.set_ylim(0, 1.05)
        ax.set_title(["Driver visible", "Driver unavailable"][j], weight="bold")
    axes[0].set_ylabel("RMSE")
    f.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    save(f, "prediction_gap")
    labels = [
        "Official endpoint",
        "Frozen, signed (+)",
        "Frozen, mean absolute",
        "Frozen, scaled absolute",
        "Oracle, signed (+)",
        "Oracle, mean absolute",
        "Oracle, scaled signed (+)",
        "Oracle, scaled absolute",
    ]
    sel = [SCORES[i] for i in (0, 1, 3, 6, 7, 9, 10, 12)]
    f, axes = plt.subplots(1, 2, figsize=(11.6, 5.8))
    f.subplots_adjust(left=0.235, right=0.965, top=0.79, bottom=0.18, wspace=0.24)
    heading(
        f,
        "What survives channel averaging?",
        "Five masks per window. (+) uses the known direction. Scaled scores require the generator variance.",
    )
    for j, (metric, title) in enumerate(
        [("auc", "ROC-AUC"), ("net", "Detection rate minus false positive rate")]
    ):
        ax = axes[j]
        y = np.arange(len(sel))[::-1]
        for i, (level, color) in enumerate([("receiver", orange), ("system", blue)]):
            g = (
                ci.query('contrast=="main" and metric==@metric and level==@level')
                .set_index("score")
                .loc[sel]
            )
            ax.errorbar(
                g.value,
                y + 0.12 - i * 0.24,
                xerr=g.hi - g.value,
                fmt="o" if i else "s",
                color=color,
                label=["Known receiver", "System"][i],
                capsize=2,
                ms=5,
            )
        ax.set_yticks(y, labels if not j else [""] * len(y))
        ax.axvline(0.5 if not j else 0, ls="--", color=gray, lw=0.8)
        ax.grid(axis="y", alpha=0.22)
        ax.set_title(title, fontsize=11, weight="bold")
        if j:
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    f.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.53, 0.039),
    )
    f.text(
        0.03,
        0.026,
        "Bars show paired 95% background intervals conditional on the three frozen models and calibration samples.",
        fontsize=9,
    )
    save(f, "readout")
    f, axes = plt.subplots(1, 2, figsize=(11.6, 5))
    f.subplots_adjust(left=0.235, right=0.95, top=0.73, bottom=0.215, wspace=0.28)
    heading(
        f,
        "The same background, two visibility states",
        "5,718 paired windows. The first eligible mask in each state is used for this diagnostic only.",
    )
    for j, level in enumerate(["receiver", "system"]):
        ax = axes[j]
        prev = None
        for i, (cond, color) in enumerate(
            [("paired_missing", gray), ("paired_visible", orange)]
        ):
            g = (
                s.query("level==@level and condition==@cond")
                .set_index("score")
                .loc[sel]
            )
            if prev is not None:
                ax.hlines(y, prev, g.auc, color="#aec7ce", lw=2)
            prev = g.auc.to_numpy()
            ax.scatter(
                g.auc,
                y,
                color=color,
                marker="o" if i else "s",
                label=["Unavailable", "Visible"][i],
                s=36 if not i else 20,
                zorder=4,
            )
        ax.set_yticks(y, labels if not j else [""] * len(y))
        ax.axvline(0.5, ls="--", lw=0.8, color=gray)
        ax.set_xlabel("ROC-AUC")
        ax.set_title(["Known receiver", "System"][j], weight="bold")
    f.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    save(f, "paired_visibility")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("records"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    check(args.root, args.out)
    plot(args.out)
