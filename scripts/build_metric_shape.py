"""Build the three frozen evidence panels from public full-precision records."""

from pathlib import Path
import numpy as np
import pandas as pd
from build_normal_reference import MET, DOM, LABEL, fmt
from build_anchored_receiver import render

D = Path(__file__).resolve().parents[1] / "docs/experiments/receiver_metric_shape"
DOMAINS = dict(zip(DOM, LABEL))
CAND = "A_drop"
PUBPAIRS = [
    ("I_center_direct", "I_keep"),
    ("I_center", "I_keep"),
    ("A_transfer_direct", "I_keep"),
    ("A_transfer", "I_keep"),
    ("I_drop", "I_keep"),
    ("A_drop", "A_keep"),
    ("A_keep", "I_keep"),
    ("A_drop", "I_drop"),
    ("A_drop", "I_keep"),
]
ADPAIRS = [
    ("U", "Z"),
    ("replay", "Z"),
    ("U", "replay"),
    ("F", "Z"),
    ("F", "U"),
    ("F", "normal_support"),
    ("F", "random_F"),
    ("normal_support", "Z"),
]


def panels():
    df = pd.read_csv(D / "entity.csv")
    df["domain"] = np.where(df.task.str.startswith("machine-"), "SMD", df.task)
    assert (
        df.groupby(["panel", "task"])[["start", "stop", "positives"]]
        .nunique()
        .to_numpy()
        .max()
        == 1
    )
    eligible = set(df[df.name == "F"].task)
    assert len(eligible) == 12
    macro = []
    pairs = []
    for panel, cohort, data in [
        ("public", "all", df[df.panel == "public"]),
        (
            "query",
            "all",
            df[(df.panel == "query") & df.name.isin(["Z", "U", "replay"])],
        ),
        ("query", "F-eligible", df[(df.panel == "query") & df.task.isin(eligible)]),
    ]:
        g = data.groupby(["domain", "name", "seed"])
        s = g[MET].mean().assign(entities=g.task.nunique()).reset_index()
        assert (
            s.entities == np.where(s.domain == "SMD", 28 if cohort == "all" else 10, 1)
        ).all()
        macro.append(s.assign(panel=panel, cohort=cohort))
        for a, b in PUBPAIRS if panel == "public" else ADPAIRS:
            if not {a, b} <= set(data.name):
                continue
            left = data[data.name == a]
            right = data[data.name == b]
            keys = ["domain", "task", "seed", "start", "stop", "positives"]
            z = left.merge(
                right, on=keys, validate="one_to_one", suffixes=("", "_base")
            )
            assert len(z) == len(left) == len(right)
            z[MET] = z[MET].to_numpy() - z[[k + "_base" for k in MET]].to_numpy()
            pairs.append(
                z[keys + MET].assign(
                    contrast=a + " minus " + b, panel=panel, cohort=cohort
                )
            )
    paired = pd.concat(pairs)
    paired.to_csv(D / "paired_entities.csv", index=False)
    out = (
        paired.groupby(["panel", "cohort", "domain", "seed", "contrast"])[MET]
        .mean()
        .reset_index()
    )
    out.to_csv(D / "paired_seeds.csv", index=False)
    by = pd.concat(macro, ignore_index=True)
    by.to_csv(D / "seed_macro.csv", index=False)
    return by, out


def grouped(df, keys, metrics):
    wide = df.groupby(keys)[metrics].agg(["mean", "std", "count"])
    wide.columns = ["_".join(c) for c in wide.columns]
    return wide.reset_index()


def build():
    by, diff = panels()
    md = [
        "# Residual metric and receiver adaptation",
        "",
        "Raw metric units. Each trained method shows mean ± sample SD over three receiver parents. Each SMD seed first averages machines equally. Blank coverage is NA. Fixed external assets have no repeat SD. All targets have historical development exposure.",
        "",
    ]
    tex = []
    archive = pd.read_csv(D.parent / "relation_residual_scale/seed_macro.csv").rename(
        columns={"method": "name"}
    )
    ext = pd.read_csv(D.parent / "native_fraction/external.csv").rename(
        columns={"method": "name"}
    )
    ext["name"] = ext.name.str.replace(r"CATCH_\d+", "CATCH", regex=True)
    comparison = pd.concat([by[by.panel == "public"], archive, ext], ignore_index=True)
    methods = [
        ("official", "Official TimeRadar", "Official / normal scaler, endpoint"),
        ("DADA", "DADA", "Official / full normal scaler, W100 offline"),
        ("TimeRCD", "TimeRCD", "Official / FIT scaler, W5000 offline"),
        ("LEFT", "LEFT", "Target normal / normal prefix, W192 offline"),
        ("CATCH", "CATCH", "Target normal / FIT scaler, W192 offline"),
        ("PCA", "PCA", "Target normal / FIT scaler"),
        ("Level deviation", "Level deviation", "Normal prefix statistics"),
        ("persistence", "Constrained persistence", "Normal source reference"),
        (
            "endpoint_network",
            "Old network precision",
            "Source normal / target normal scaler",
        ),
        ("endpoint_simple", "Simple precision", "Source normal / target normal scaler"),
        (
            "I_keep",
            "Isotropic conditional scale",
            "Source normal / target normal scaler",
        ),
        (
            CAND,
            "Directional scale without projection",
            "Source normal / target normal scaler",
        ),
    ]
    pub = comparison[comparison.name.isin([m[0] for m in methods])].copy()
    pub["permission"] = pub.name.map({k: p for k, n, p in methods})
    grouped(pub, ["permission", "name", "domain"], MET).to_csv(
        D / "table1.csv", index=False
    )

    def display(title, src, choices):
        for k in MET:
            rows = []
            for key, title_, cond in choices:
                r = src[src.name == key]
                rows.append([cond, title_, *[fmt(r[r.domain == d][k]) for d in DOM]])
            render(
                md,
                tex,
                title + " — " + k.replace("_", "-"),
                pd.DataFrame(rows, columns=["Panel", "Readout / comparison", *LABEL]),
            )

    display("1. Public detection", pub, methods)
    query = by[by.panel == "query"].copy()
    grouped(query, ["cohort", "name", "domain", "entities"], MET).to_csv(
        D / "table2.csv", index=False
    )
    for cohort, g in query.groupby("cohort", sort=False):
        display(
            "2. Isolated query, " + cohort,
            g,
            [
                (s, s, cohort)
                for s in ["Z", "replay", "U", "F", "normal_support", "random_F"]
                if s in set(g.name)
            ],
        )
    shape = by[by.panel == "public"]
    grouped(shape, ["name", "domain", "entities"], MET).to_csv(
        D / "table3.csv", index=False
    )
    display(
        "3. Matched corners and frozen-fit interventions",
        shape,
        [
            (n, n, "Public")
            for n in [
                "I_keep",
                "I_center_direct",
                "I_center",
                "A_transfer_direct",
                "A_transfer",
                "I_drop",
                "A_keep",
                "A_drop",
            ]
        ],
    )
    for (panel, cohort), g in diff.groupby(["panel", "cohort"], sort=False):
        display(
            "Paired differences, " + panel + ", " + cohort,
            g.rename(columns={"contrast": "name"}),
            [(n, n, cohort) for n in g.contrast.unique()],
        )

    auc = pd.read_csv(D / "probe_auc.csv")
    trace = pd.read_csv(D / "probe_trace.csv.gz")
    s = (
        auc.groupby(["model", "seed", "contrast", "readout"])
        .auc.mean()
        .unstack()
        .reset_index()
        .rename(columns={"local": "local_auc", "system": "system_auc"})
    )
    all_views = trace.groupby(["model", "seed", "lag", "noise", "view"]).agg(
        top_rate=("in_top", "mean"),
        own=("contribution", "mean"),
        other=("other", "mean"),
        system=("system", "mean"),
    )
    all_views["own_when_selected"] = (
        trace[trace.in_top]
        .groupby(["model", "seed", "lag", "noise", "view"])
        .contribution.mean()
    )
    all_views.to_csv(D / "mechanism_views.csv")
    visits = (
        trace[trace.view == "delay"]
        .groupby(["model", "seed"])
        .agg(
            top_rate=("in_top", "mean"),
            own=("contribution", "mean"),
            other=("other", "mean"),
        )
    )
    visits["own_when_selected"] = (
        trace[(trace.view == "delay") & trace.in_top]
        .groupby(["model", "seed"])
        .contribution.mean()
    )
    s = s.merge(visits.reset_index(), on=["model", "seed"])
    s.to_csv(D / "mechanism_seeds.csv", index=False)
    for contrast in ["delay-propagated", "weak-clean"]:
        g = s[s.contrast == contrast]
        cols = ["local_auc", "system_auc"] + (
            ["top_rate", "own_when_selected", "other"]
            if contrast == "delay-propagated"
            else []
        )
        frame = pd.DataFrame(
            [[n, *[fmt(r[c]) for c in cols]] for n, r in g.groupby("model")],
            columns=["Readout", *cols],
        )
        md.extend(
            ["## 3. Controlled " + contrast, "", frame.to_markdown(index=False), ""]
        )
        tex.append(
            frame.to_latex(
                index=False, escape=True, caption="Controlled " + contrast
            ).replace("±", r"$\pm$")
        )
    normal = pd.read_csv(D / "normal_tails.csv.gz")
    tail = normal[
        (normal.group == "low_history_scale") & (normal.statistic == "energy")
    ].copy()
    tail["domain"] = np.where(
        tail.record.str.startswith("machine-"), "SMD", tail.record.str.split("-").str[0]
    )
    tail = (
        tail[tail.domain.isin(DOM)].groupby(["model", "domain"]).p99.median().unstack()
    )
    tail["HAI holdout NLL"] = (
        normal[
            normal.record.str.startswith("holdout-HAI")
            & (normal.group == "all")
            & (normal.statistic == "physical_nll")
        ]
        .groupby("model")["mean"]
        .mean()
    )
    tail.to_csv(D / "table3_normal.csv")
    caption = "Normal receiver energy P99, median over record/seed panels, and physical NLL per coordinate"
    rows = (
        tail[DOM + ["HAI holdout NLL"]].rename(columns=DOMAINS).round(4).reset_index()
    )
    md.extend(["## 3. " + caption, "", rows.to_markdown(index=False), ""])
    tex.append(rows.to_latex(index=False, escape=True, caption=caption))
    updates = pd.read_csv(D / "updates.csv")
    coverage = updates.pivot_table(
        index="task",
        columns=["init", "mode"],
        values="seed",
        aggfunc="count",
        fill_value=0,
    )
    coverage.columns = [f"{init}_{method}" for init, method in coverage.columns]
    coverage["F_eligible"] = coverage["fresh_F"].eq(3)
    coverage.to_csv(D / "coverage.csv")
    (D / "TABLES.md").write_text("\n".join(md).strip() + "\n", encoding="utf8")
    (D / "tables.tex").write_text("\n".join(tex), encoding="utf8")


if __name__ == "__main__":
    build()
