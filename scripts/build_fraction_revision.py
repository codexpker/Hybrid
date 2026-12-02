"""Build review tables and figure solely from checked full-precision result files."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments/native_fraction_revision"
MET = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
DOM = ["PSM", "SWAT", "SMD"]


def values(data):
    x = np.array(data, dtype=float)
    if not len(x):
        return "NA"
    if len(x) == 1:
        return f"{x[0]:.5f}"
    return f"{x.mean():.5f} ± {x.std(ddof=1):.5f}"


def tables():
    d = pd.read_csv(ROOT / "seed_macro.csv")
    ext = pd.read_csv(ROOT.parent / "native_fraction/external.csv")
    m = d[(d.panel == "public") & (d.cohort == "available")]
    panels = {}

    def panel(title, defs, source, domain_names=DOM):
        for met in MET:
            rows = {}
            for label, v, name in defs:
                rows[label] = [
                    values(
                        source[
                            (source.variant == v)
                            & (source.name == name)
                            & (source.domain == dom)
                        ][met]
                    )
                    for dom in domain_names
                ]
            panels[title + " — " + met.replace("_", "-")] = pd.DataFrame.from_dict(
                rows,
                orient="index",
                columns=[dom.replace("SWAT", "SWaT") for dom in domain_names],
            )

    exnames = [
        ("Official TimeRadar", "official"),
        ("DADA", "DADA"),
        ("TimeRCD", "TimeRCD"),
        ("Level deviation", "Level deviation"),
        ("LEFT (target normal)", "LEFT"),
        ("CATCH (target normal)", "CATCH"),
        ("PCA (target normal)", "PCA"),
    ]
    ex = ext.rename(columns={"method": "variant"}).copy()
    ex.loc[ex.variant.str.startswith("CATCH"), "variant"] = "CATCH"
    ex["name"] = "external"
    panel(
        "Public common points; archived training permissions",
        [(name, v, "external") for name, v in exnames],
        ex,
    )
    panel(
        "Public common points; normal sources only",
        [
            ("Prior adaptive density", "old", "Z_raw"),
            ("Revised time", "time", "Z_tail"),
            ("Revised Fourier", "fourier", "Z_tail"),
            ("Revised adaptive", "full", "Z_tail"),
        ],
        m,
    )
    panel(
        "Public common points; target normal FIT and SELECT",
        [
            ("Fresh target training", "full", "N_fresh_tail"),
            ("Source then target training", "full", "N_source_tail"),
        ],
        m,
    )
    panel(
        "Mechanism ablation; same normal-source budget",
        [
            ("Original mean, capped precision, NLL max", "old", "Z_raw"),
            ("Precision alone", "scale", "Z_raw"),
            ("Readout alone", "old", "Z_tail"),
            ("Precision + readout", "scale", "Z_tail"),
            ("Aligned mean alone", "mean", "Z_raw"),
            ("Aligned mean + readout", "mean", "Z_tail"),
            ("Aligned mean + precision", "full", "Z_raw"),
            ("Complete revision", "full", "Z_tail"),
        ],
        m,
    )
    q = d[(d.panel == "query") & (d.cohort == "available")]
    panel(
        "Full isolated QUERY (SMD 28)",
        [("Source Z", "full", "Z_tail"), ("Mixed U", "full", "U")],
        q,
    )
    q = d[(d.panel == "query") & (d.cohort == "eligible")]
    panel(
        "Support-eligible QUERY (SMD 10)",
        [
            (n, "full", v)
            for n, v in [
                ("Z", "Z_tail"),
                ("U", "U"),
                ("F", "F"),
                ("Normal support alone", "normal_support"),
                ("Fresh-network F, seed 2025", "random_F"),
            ]
        ],
        q,
    )
    md = [
        "# Public detection, adaptation and mechanism controls",
        "",
        "All four metrics are in 0–1 units. Entries with ± give mean and sample SD across three paired training seeds. SMD is macro-averaged per seed before repeat statistics. Single archived references have no fabricated SD. CATCH aggregates its three archived runs. The non-causal external window scores retain their original availability; the new score is available at the eighth observed endpoint. External methods retain their original statistical permissions. F uses one event per eligible task. [Entity metrics](entity.csv) · [Individual paired contrasts](entity_pairs.csv) · [Seed and cohort identity](seed_macro.csv)",
        "",
    ]
    tex = ["% Input into a LaTeX document with booktabs and UTF-8 support."]
    for title, df in panels.items():
        md += ["## " + title, "", df.to_markdown(), ""]
        tex += [
            "% " + title,
            r"\begin{table}[htbp]\centering\small",
            r"\caption{" + title.replace("—", "--").replace("±", r"$\pm$") + "}",
            df.map(lambda a: a.replace("±", r"$\pm$")).to_latex(escape=False),
            r"\end{table}",
        ]
    (ROOT / "TABLES.md").write_text("\n".join(md).rstrip() + "\n", encoding="utf8")
    (ROOT / "tables.tex").write_text("\n".join(tex) + "\n", encoding="utf8")


def figure():
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.8), layout="constrained")
    blue = "#245b83"
    orange = "#b65a20"
    ax = axs[0, 0]
    d = pd.read_csv(ROOT / "low_noise_fit.csv")
    d = d[d.step == 800]
    ax.bar([0, 1], d.sd, color=[blue, orange], width=0.55)
    ax.axhline(0.04, color="black", ls="--", label="True SD = 0.04")
    ax.scatter(
        [0, 1], d.rmse, color="black", marker="x", label="Held-out prediction RMSE"
    )
    ax.set(
        xticks=[0, 1],
        xticklabels=["Capped", "Scale + shape"],
        ylabel="Receiver units",
        title="A   Normal low-noise fit, independent records",
    )
    ax.legend(fontsize=8)
    ax = axs[0, 1]
    d = pd.read_csv(ROOT / "all_oracle_auc.csv").query(
        'variant=="old" and positive=="extra_delay" and control=="propagated"'
    )
    z = d.groupby(["mean", "precision", "stat"]).auc.mean()
    keys = [
        ("learned", "learned"),
        ("analytic", "learned"),
        ("learned", "analytic"),
        ("analytic", "analytic"),
    ]
    t = np.arange(4)
    for off, stat, col in [(-0.17, "local", blue), (0.17, "system", orange)]:
        ax.bar(
            t + off,
            [z.loc[(*k, stat)] for k in keys],
            width=0.32,
            color=col,
            label=stat,
        )
    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.set(
        ylim=(0, 1.05),
        xticks=t,
        xticklabels=["L/L", "A/L", "L/A", "A/A"],
        ylabel="Record AUC",
        xlabel="Mean / precision (A = generator, L = learned)",
        title="B   Lag 8: extra delay versus normal propagation",
    )
    ax.legend(fontsize=8)
    ax = axs[1, 0]
    d = pd.read_csv(ROOT / "normal_full.csv")
    d = d[d.domain.str.startswith("machine") & d.role.eq("select")]
    for i, (method, col) in enumerate(
        [("persistence", "#555"), ("local_relation", orange), ("model", blue)]
    ):
        v = d[d.predictor == method].sort_values("domain")
        ax.scatter(
            np.arange(len(v)) + (i - 1) * 0.13, v.mse, s=12, label=method, color=col
        )
    ax.set(
        yscale="log",
        xlabel="28 machines, sorted by ID",
        ylabel="Normal SELECT MSE (log axis)",
        title="C   Forecast quality across machines",
    )
    ax.legend(fontsize=8)
    ax = axs[1, 1]
    d = pd.read_csv(ROOT / "controlled_auc.csv").query(
        'positive=="extra_delay" and control=="propagated"'
    )
    z = d.groupby(["lag", "stat"]).auc.mean()
    for off, stat, col in [(-0.17, "local_cross", blue), (0.17, "system", orange)]:
        ax.bar(
            np.arange(3) + off,
            [z.loc[(i, stat)] for i in (1, 4, 8)],
            width=0.32,
            color=col,
            label=stat,
        )
    oracle = pd.read_csv(ROOT / "all_oracle_auc.csv")
    raw = oracle.query(
        'variant=="full" and mean=="learned" and precision=="learned" and positive=="extra_delay" and control=="propagated" and stat=="local"'
    ).auc.mean()
    ax.scatter([2], [raw], color="black", marker="D", label="local NLL (lag 8)")
    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.set(
        xticks=np.arange(3),
        xticklabels=[1, 4, 8],
        ylim=(0, 1.05),
        xlabel="Generating lag",
        ylabel="Record AUC",
        title="D   Source-trained revision: local to system score",
    )
    ax.legend(fontsize=8)
    for ax in axs.ravel():
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "normal_relation.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    tables()
    figure()
