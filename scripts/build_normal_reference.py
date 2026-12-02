"""Build all paper panels from archived, full-precision entity metrics."""

from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "docs/experiments/native_normal_reference"
MET = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
DOM = ["PSM", "SWAT", "SMD"]
LABEL = ["PSM", "SWaT", "SMD"]


def fmt(a):
    return (
        "NA"
        if not len(a)
        else (
            f"{a.mean():.5f} ± {a.std(ddof=1):.5f}"
            if len(a) > 1
            else f"{a.iloc[0]:.5f}"
        )
    )


def build():
    df = pd.read_csv(D / "entity.csv")
    old = pd.read_csv(D.parent / "native_fraction_revision/entity.csv")
    old = old[
        (old.variant == "full") & old.name.isin(["Z_raw", "Z_tail", "N_source_tail"])
    ]
    old = old.copy()
    old["variant"] = "archive"
    df = pd.concat([df, old], ignore_index=True)
    df["domain"] = np.where(df.task.str.startswith("machine-"), "SMD", df.task)
    assert (
        df.groupby(["task", "panel"])[["start", "stop", "positives"]]
        .nunique()
        .max()
        .max()
        == 1
    )
    eligible = set(df[df.name == "F"].task)
    assert len(eligible) == 12
    blocks = []
    for cohort, tasks in [("all", set(df.task)), ("F-eligible", eligible)]:
        macro = df[df.task.isin(tasks)].groupby(
            ["domain", "panel", "variant", "name", "seed"]
        )
        s = (
            macro[MET]
            .mean()
            .assign(n_entities=macro.task.nunique(), cohort=cohort)
            .reset_index()
        )
        blocks.append(s)
    macro = pd.concat(blocks, ignore_index=True)
    macro.to_csv(D / "seed_macro.csv", index=False)
    ext = pd.read_csv(D.parent / "native_fraction/external.csv")
    ext["group"] = ext.method.str.replace(r"CATCH_\d+", "CATCH", regex=True)
    panels = []

    def panel(title, definitions, p="public", c="all"):
        tab = macro[(macro.panel == p) & (macro.cohort == c)]
        for metric in MET:
            rows = []
            for permission, label, variant, method in definitions:
                g = (
                    ext[ext.group == method]
                    if variant == "external"
                    else tab[(tab.variant == variant) & (tab.name == method)]
                )
                assert len(g), (title, label, method)
                rows.append(
                    [permission, label] + [fmt(g[g.domain == d][metric]) for d in DOM]
                )
            panels.append(
                (
                    title + " — " + metric,
                    pd.DataFrame(
                        rows, columns=["Training permission", "Method", *LABEL]
                    ),
                )
            )

    panel(
        "Public common endpoints",
        [
            ("Official pretrained", "TimeRadar", "external", "official"),
            ("Official pretrained", "DADA", "external", "DADA"),
            ("Official pretrained", "TimeRCD", "external", "TimeRCD"),
            ("Normal statistics", "Level deviation", "external", "Level deviation"),
            ("Target normal", "LEFT", "external", "LEFT"),
            ("Target normal", "CATCH", "external", "CATCH"),
            ("Target normal", "PCA", "external", "PCA"),
            ("Normal source Z", "Previous complete", "archive", "Z_tail"),
            ("Normal source Z", "Supported normal reference", "full", "Z_one"),
            ("Source + target normal N", "Previous model", "archive", "N_source_tail"),
            ("Source + target normal N", "Supported normal reference", "full", "N_one"),
        ],
    )
    panel(
        "Mechanism controls on the public axis",
        [
            ("Source Z", "Previous weights, maximum NLL", "archive", "Z_raw"),
            ("Source Z", "Previous weights, two-sided", "archive", "Z_tail"),
            ("Source Z", "Previous weights, one-sided", "old", "Z_one"),
            ("Source Z", "Supported affine only, one-sided", "protected", "Z_one"),
            (
                "Source Z",
                "Normal interval only, one-sided (one seed)",
                "anchor",
                "Z_one",
            ),
            ("Source Z", "Full weights, maximum NLL", "full", "Z_nll"),
            ("Source Z", "Full weights, two-sided", "full", "Z_two"),
            ("Source Z", "Full, one-sided", "full", "Z_one"),
            ("Source Z", "Matched time coordinates", "time", "Z_one"),
            ("Source Z", "Matched Fourier coordinates", "fourier", "Z_one"),
        ],
    )
    z = ("Source Z", "Frozen model", "full", "Z_one")
    u = ("Mixed U + source", "Robust prediction replay", "full", "U")
    panel(
        "Isolated QUERY; SMD all machines",
        [
            z,
            ("Mixed U", "Ordinary prediction update", "full", "ordinary"),
            ("Mixed U + source", "Ordinary prediction replay", "full", "replay"),
            u,
        ],
        "query",
    )
    panel(
        "Isolated QUERY; matched F eligibility",
        [
            z,
            u,
            (
                "Normal support + source",
                "Normal continuation",
                "full",
                "normal_support",
            ),
            ("One event + source", "Event-ranked F", "full", "F"),
        ],
        "query",
        "F-eligible",
    )
    pairs = []
    contrasts = [
        ("public", "all", "full", "Z_one", "archive", "Z_tail"),
        ("public", "all", "full", "Z_one", "protected", "Z_one"),
        ("public", "all", "full", "Z_one", "time", "Z_one"),
        ("public", "all", "full", "N_one", "full", "Z_one"),
        ("query", "all", "full", "U", "full", "Z_one"),
        ("query", "all", "full", "U", "full", "replay"),
        ("query", "F-eligible", "full", "F", "full", "Z_one"),
        ("query", "F-eligible", "full", "F", "full", "normal_support"),
    ]
    for p, c, v1, n1, v0, n0 in contrasts:
        sub = macro[(macro.panel == p) & (macro.cohort == c)]

        def view(v, n):
            return sub[(sub.variant == v) & (sub.name == n)].set_index(
                ["domain", "seed"]
            )[MET]

        delta = (view(v1, n1) - view(v0, n0)).reset_index()
        pairs.append(
            delta.assign(panel=p, cohort=c, contrast=f"{v1}/{n1} minus {v0}/{n0}")
        )
    pd.concat(pairs).to_csv(D / "paired.csv", index=False)
    md = [
        "# Public detection, normal-reference controls and adaptation",
        "",
        "Each cell gives the mean and sample SD across three training seeds where available. Fixed references and single runs have no repeat SD. Within each seed SMD weights each machine equally. The public and mixed panels retain separate time axes. SMD uses 28 machines for public/Z/U and ten for F comparisons. All scores are available at the last observed point of the eight-point block. External rows retain their original context and training permissions. Values are in original 0–1 units.",
        "",
    ]
    tex = []
    for title, frame in panels:
        md.extend(["## " + title, "", frame.to_markdown(index=False), ""])
        fragment = frame.to_latex(
            index=False,
            escape=True,
            column_format="llrrr",
            caption=title.replace("_", r"\_"),
        ).replace("±", r"$\pm$")
        fragment = fragment.replace(r"\begin{table}", r"\begin{table*}[t]").replace(
            r"\end{table}", r"\end{table*}"
        )
        fragment = fragment.replace(
            r"\begin{tabular}", r"\centering\resizebox{\textwidth}{!}{\begin{tabular}"
        ).replace(r"\end{tabular}", r"\end{tabular}}")
        tex.append(fragment)
    (D / "TABLES.md").write_text("\n".join(md).rstrip() + "\n", encoding="utf8")
    (D / "tables.tex").write_text("\n".join(tex), encoding="utf8")


def diagnostics_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    data = pd.read_csv(D / "extrapolation.csv")
    for role, color in [("fit", "#226580"), ("select", "#c46a26")]:
        sub = data[data.role == role]
        axes[0].scatter(
            np.log10(1 + sub.old_mse),
            np.log10(1 + sub.new_mse),
            s=16,
            alpha=0.65,
            color=color,
            label=role.upper(),
        )
    axes[0].plot([0, 6.4], [0, 6.4], ls=":", color="gray")
    axes[0].set(
        xlabel="Earlier model, log10(1 + MSE)",
        ylabel="Revised model, log10(1 + MSE)",
        title="A   Normal windows on machine-2-1",
    )
    axes[0].legend(frameon=False)
    data = pd.read_csv(D / "controlled_controls.csv")
    tab = (
        data[data.unit == "system"].groupby(["contrast", "stage"]).auc.mean().unstack()
    )
    factors = ["weak-clean", "delay-propagated", "persistent-clean"]
    for variant, label, marker in [
        ("old", "Earlier weights, one-sided", "o"),
        ("protected", "Supported historical fit", "s"),
        ("full", "Full normal reference", "D"),
    ]:
        axes[1].plot(range(3), tab.loc[factors, variant], marker=marker, label=label)
    axes[1].axhline(0.5, ls=":", color="gray")
    axes[1].set(
        xticks=range(3),
        xticklabels=["Weak / clean", "Delay / propagated", "Persistent / clean"],
        ylim=(0.45, 0.90),
        ylabel="System AUC",
        title="B   Paired controlled records",
    )
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(D / "diagnostics.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    build()
    diagnostics_figure()
