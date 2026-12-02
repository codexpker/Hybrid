"""Rebuild absolute paper tables, paired results and the evidence-transmission figure."""

from pathlib import Path
import pandas as pd
import numpy as np
from build_normal_reference import fmt, MET, DOM, LABEL

D = Path(__file__).resolve().parents[1] / "docs/experiments/receiver_conditional"


def build():
    new = pd.read_csv(D / "entity.csv")
    old = pd.read_csv(D.parent / "native_normal_reference/entity.csv")
    old = old[old.variant == "full"].copy()
    old["variant"] = "previous"
    external = pd.read_csv(D.parent / "native_fraction/external.csv")
    external["group"] = external.method.str.replace(r"CATCH_\d+", "CATCH", regex=True)
    data = pd.concat([new, old], ignore_index=True)
    assert (
        data.groupby(["task", "panel"])[["start", "stop", "positives"]]
        .nunique()
        .max()
        .max()
        == 1
    )
    data["domain"] = np.where(data.task.str.startswith("machine-"), "SMD", data.task)
    eligible = set(new[new.name == "F"].task)
    assert len(eligible) == 12
    rows = []
    for label, subset in [("all", data), ("eligible", data[data.task.isin(eligible)])]:
        g = subset.groupby(["variant", "name", "panel", "seed", "domain"])
        rows.append(
            g[MET].mean().assign(machines=g.task.nunique(), cohort=label).reset_index()
        )
    macro = pd.concat(rows, ignore_index=True)
    macro.to_csv(D / "seed_macro.csv", index=False)
    sections = []

    def add(title, defs, p="public", c="all"):
        tab = macro[(macro.panel == p) & (macro.cohort == c)]
        for met in MET:
            rows = []
            for permission, desc, v, name in defs:
                g = (
                    external[external.group == name]
                    if v == "ext"
                    else tab[(tab.variant == v) & (tab.name == name)]
                )
                assert len(g), (v, name)
                rows.append(
                    [permission, desc, *[fmt(g[g.domain == dom][met]) for dom in DOM]]
                )
            sections.append(
                (
                    title + " — " + met,
                    pd.DataFrame(
                        rows, columns=["Training permission", "Detector", *LABEL]
                    ),
                )
            )

    z = ("Normal source", "Endpoint conditional", "endpoint", "Z")
    u = ("Mixed + source", "Robust replay", "endpoint", "U")
    f = ("One event + source", "Event-ranked decoder", "endpoint", "F")
    add(
        "Public common points",
        [
            ("Pretrained", "TimeRadar", "ext", "official"),
            ("Pretrained", "DADA", "ext", "DADA"),
            ("Pretrained", "TimeRCD", "ext", "TimeRCD"),
            ("Normal statistics", "Level deviation", "ext", "Level deviation"),
            ("Target normal", "LEFT", "ext", "LEFT"),
            ("Target normal", "CATCH", "ext", "CATCH"),
            ("Target normal", "PCA", "ext", "PCA"),
            ("Normal source", "Constrained persistence", "simple", "Z"),
            ("Normal source", "Previous model", "previous", "Z_one"),
            z,
            ("Target normal", "Constrained persistence", "simple", "N_fresh"),
            ("Source + target normal", "Previous model", "previous", "N_one"),
            ("Target normal", "Endpoint from scratch", "endpoint", "N_fresh"),
            ("Source + target normal", "Endpoint conditional", "endpoint", "N_source"),
        ],
    )
    add(
        "Mixed learning; all eligible numerical streams",
        [
            z,
            ("Mixed", "Ordinary, 32 target slots", "endpoint", "ordinary32"),
            ("Mixed", "Ordinary, 16 shared target slots", "endpoint", "ordinary"),
            ("Mixed + source", "Gaussian replay", "endpoint", "replay"),
            u,
            ("Mixed + source", "No project network pretraining", "endpoint", "fresh_U"),
            ("Mixed + source", "Archived 12-coefficient update", "previous", "U"),
        ],
        "query",
    )
    add(
        "Matched one-event cohort",
        [
            z,
            u,
            f,
            (
                "Normal support + source",
                "No event ranking",
                "endpoint",
                "normal_support",
            ),
            (
                "One event + source",
                "No project network pretraining",
                "endpoint",
                "fresh_F",
            ),
            ("One event + source", "Archived 12-coefficient update", "previous", "F"),
        ],
        "query",
        "eligible",
    )
    add(
        "Receiver conditioning and representation",
        [
            ("Normal source", "Constrained persistence", "simple", "Z"),
            ("Normal source", "Archived analytic history model", "previous", "Z_one"),
            ("Normal source", "Matched past-only condition", "history", "Z"),
            ("Normal source", "Endpoint, time coordinates", "time", "Z"),
            ("Normal source", "Endpoint, Fourier coordinates", "fourier", "Z"),
            z,
            (
                "Source + target normal",
                "Matched past-only condition",
                "history",
                "N_source",
            ),
            ("Source + target normal", "Endpoint conditional", "endpoint", "N_source"),
        ],
    )
    contrasts = [
        ("public", "all", "Z", "history", "Z"),
        ("public", "all", "Z", "previous", "Z_one"),
        ("public", "all", "Z", "simple", "Z"),
        ("public", "all", "Z", "time", "Z"),
        ("public", "all", "Z", "fourier", "Z"),
        ("public", "all", "N_source", "endpoint", "N_fresh"),
        ("query", "all", "U", "endpoint", "Z"),
        ("query", "all", "U", "endpoint", "replay"),
        ("query", "all", "U", "endpoint", "ordinary32"),
        ("query", "all", "U", "endpoint", "fresh_U"),
        ("query", "eligible", "F", "endpoint", "normal_support"),
        ("query", "eligible", "F", "endpoint", "Z"),
        ("query", "eligible", "F", "endpoint", "fresh_F"),
    ]
    deltas = []
    for panel, cohort, n, v0, n0 in contrasts:
        g = macro[(macro.panel == panel) & (macro.cohort == cohort)]
        left = g[(g.variant == "endpoint") & (g.name == n)].set_index(
            ["domain", "seed"]
        )[MET]
        right = g[(g.variant == v0) & (g.name == n0)].set_index(["domain", "seed"])[MET]
        if v0 == "simple":
            right = (
                left[[MET[0]]]
                .reset_index()[["domain", "seed"]]
                .merge(right.reset_index().drop(columns="seed"), on="domain")
                .set_index(["domain", "seed"])
            )
        delta = (left - right).reset_index()
        assert delta[MET].notna().all().all()
        deltas.append(
            delta.assign(contrast=f"{n} minus {v0}/{n0}", panel=panel, cohort=cohort)
        )
    pd.concat(deltas, ignore_index=True).to_csv(D / "paired.csv", index=False)
    note = "Entries are mean ± sample SD across three network training seeds after equal machine averaging. Fixed or single archived controls have no repeat SD. Public and QUERY panels are separate. The one-event cohort uses the same ten SMD machines for Z/U/F; public and mixed panels use all 28. Endpoints are available only once the final block observation is present. External methods retain their own training and temporal permissions."
    md = ["# Receiver-conditional detection", "", note, ""]
    tex = []
    for title, frame in sections:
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
        tex.append(
            fragment.replace(
                r"\begin{tabular}",
                r"\centering\resizebox{\textwidth}{!}{\begin{tabular}",
            ).replace(r"\end{tabular}", r"\end{tabular}}")
        )
    (D / "TABLES.md").write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")
    (D / "tables.tex").write_text("\n".join(tex), encoding="utf-8")


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = pd.read_csv(D / "relation_normal.csv")
    f, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for v, style in [("history", "--o"), ("endpoint", "-s")]:
        g = d[(d.v == v) & (d["mode"] == "source") & (d.noise == 0.04)]
        axes[0].plot(g.lag, g.rmse, style, label=v)
    axes[0].set(
        xlabel="Generating lag (observations)",
        ylabel="Follower RMSE",
        title="A   Low-noise normal followers",
        xticks=[4, 8, 16],
    )
    axes[0].legend(frameon=False)
    d = pd.read_csv(D / "relation_auc.csv")
    for v, style in [("history", "--o"), ("endpoint", "-s")]:
        g = (
            d[(d.v == v) & (d["mode"] == "source") & (d.unit == "system")]
            .groupby("comparison")
            .auc.mean()
        )
        axes[1].plot(
            range(3),
            g[["weak-clean", "delay-clean", "delay-propagated"]],
            style,
            label=v,
        )
    axes[1].axhline(0.5, ls=":", color="gray")
    axes[1].set(
        xticks=range(3),
        xticklabels=["Weak / clean", "Delay / clean", "Delay / propagated"],
        ylabel="System AUC",
        ylim=(0.45, 1),
        title="B   Fixed deployed readout",
    )
    axes[1].tick_params(axis="x", labelsize=8)
    f.savefig(D / "receiver_diagnosis.png", dpi=180)
    plt.close(f)


if __name__ == "__main__":
    build()
    figure()
