"""Generate the three paper panels, their denominators and paired differences from CSV."""

from pathlib import Path
import numpy as np
import pandas as pd
from build_normal_reference import DOM, MET, LABEL, fmt

D = Path(__file__).resolve().parents[1] / "docs/experiments/anchored_receiver"


def render(md, tex, caption, table):
    md.extend(["## " + caption, "", table.to_markdown(index=False), ""])
    t = table.to_latex(
        index=False, escape=True, caption=caption, column_format="llrrr"
    ).replace("±", r"$\pm$")
    tex.append(
        t.replace(r"\begin{table}", r"\begin{table*}[t]")
        .replace(r"\end{table}", r"\end{table*}")
        .replace(
            r"\begin{tabular}",
            r"\centering\resizebox{\textwidth}{!}{\begin{tabular}",
        )
        .replace(r"\end{tabular}", r"\end{tabular}}")
    )


def build():
    new = pd.read_csv(D / "entity.csv")
    old = pd.read_csv(D.parent / "receiver_conditional/entity.csv")
    old = old[old.variant.isin(["endpoint", "simple"])].copy()
    old.loc[old.variant == "endpoint", "variant"] = "archived"
    data = pd.concat([new, old], ignore_index=True)
    assert (
        data.groupby(["task", "panel"])[["positives", "start", "stop"]]
        .nunique()
        .max()
        .max()
        == 1
    )
    external = pd.read_csv(D.parent / "native_fraction/external.csv")
    external["name"] = external.method.str.replace(r"CATCH_\d+", "CATCH", regex=True)
    eligible = set(new[new.name == "F"].task)
    assert len(eligible) == 12
    data["domain"] = np.where(data.task.str.startswith("machine-"), "SMD", data.task)
    groups = []
    for label, df in [("all", data), ("eligible", data[data.task.isin(eligible)])]:
        g = df.groupby(["domain", "seed", "panel", "variant", "name"])
        groups.append(
            g[MET].mean().assign(cohort=label, machines=g.task.nunique()).reset_index()
        )
    macro = pd.concat(groups, ignore_index=True)
    macro.to_csv(D / "seed_macro.csv", index=False)

    def pick(v, k, panel, cohort):
        return macro[
            (macro.variant == v)
            & (macro.name == k)
            & (macro.panel == panel)
            & (macro.cohort == cohort)
        ]

    full = ("Source normal", "Anchored conditional", "endpoint", "Z")
    simple = ("Source normal statistics", "Constrained persistence", "simple", "Z")
    archived = ("Source normal", "Previous receiver model", "archived", "Z")
    panels = [
        (
            "Public detection",
            "public",
            "all",
            [
                (perm, name, "external", raw)
                for perm, name, raw in [
                    ("Official pretrained", "TimeRadar", "official"),
                    ("Official pretrained", "DADA", "DADA"),
                    ("Official pretrained", "TimeRCD", "TimeRCD"),
                    ("Normal statistics", "Level deviation", "Level deviation"),
                    ("Target normal", "LEFT", "LEFT"),
                    ("Target normal", "CATCH", "CATCH"),
                    ("Target normal", "PCA", "PCA"),
                ]
            ]
            + [simple, archived, full],
        ),
        (
            "Mixed adaptation",
            "query",
            "all",
            [
                full,
                ("Mixed", "Ordinary (32 target)", "endpoint", "ordinary"),
                ("Mixed + source", "Gaussian replay", "endpoint", "replay"),
                ("Mixed + source", "Robust replay", "endpoint", "U"),
                ("Mixed + source", "No project pretraining", "random", "U"),
                ("Mixed + source", "Previous robust replay", "archived", "U"),
            ],
        ),
        (
            "One-event transfer",
            "query",
            "eligible",
            [
                full,
                ("Mixed + source", "Robust replay", "endpoint", "U"),
                (
                    "Normal support + source",
                    "Normal continuation",
                    "endpoint",
                    "normal_support",
                ),
                ("Event + source", "One-event F", "endpoint", "F"),
                ("Event + source", "No project pretraining", "random", "F"),
                ("Event + source", "Previous one-event F", "archived", "F"),
            ],
        ),
        (
            "Matched mechanism controls",
            "public",
            "all",
            [
                full,
                ("Source normal", "Past-only conditional", "history", "Z"),
                ("Source normal", "Joint Gaussian NLL", "joint", "Z"),
                ("Source normal", "Pure time", "time", "Z"),
            ],
        ),
        (
            "Fixed archived weights, seed 2025",
            "public",
            "all",
            [
                (
                    "Source normal FIT",
                    "Mean / precision: " + k.replace("_", " / "),
                    "cross",
                    k,
                )
                for k in ("net_net", "simple_simple", "net_simple", "simple_net")
            ],
        ),
    ]
    md = [
        "# Receiver-conditional detection from a normal reference",
        "",
        "Raw metrics. Network entries are means with sample SD over three paired training seeds. Public and mixed panels include all 28 SMD machines; every one-event row uses the same ten eligible machines. Each machine has equal weight within seed. Fixed weights have no repeat SD. External detectors keep their archived standardization, training rights and timing. CATCH has three archived repeats where available. An endpoint becomes available at the last of the eight observations.",
        "",
    ]
    tex = []
    for title, panel, cohort, methods in panels:
        for metric in MET:
            lines = []
            for perm, method, v, k in methods:
                g = (
                    external[external.name == k]
                    if v == "external"
                    else pick(v, k, panel, cohort)
                )
                assert len(g), (k, v)
                lines.append(
                    [perm, method, *[fmt(g[g.domain == d][metric]) for d in DOM]]
                )
            table = pd.DataFrame(lines, columns=["Permission", "Method", *LABEL])
            caption = title + " — " + metric.replace("_", "-")
            render(md, tex, caption, table)
    ds = []
    for p, c, method, v, k in [
        *[
            ("public", "all", "Z", v, "Z")
            for v in ("simple", "archived", "history", "joint", "time")
        ],
        *[
            ("query", "all", "U", v, k)
            for v, k in [
                ("endpoint", "Z"),
                ("endpoint", "replay"),
                ("endpoint", "ordinary"),
                ("random", "U"),
            ]
        ],
        *[
            ("query", "eligible", "F", v, k)
            for v, k in [
                ("endpoint", "Z"),
                ("endpoint", "U"),
                ("endpoint", "normal_support"),
                ("random", "F"),
            ]
        ],
    ]:
        a = pick("endpoint", method, p, c)
        b = pick(v, k, p, c)
        join = ["domain"] if v == "simple" else ["domain", "seed"]
        m = a.merge(
            b[join + MET], on=join, validate="many_to_one", suffixes=("", "_control")
        )
        assert len(m) == 9
        m[MET] = m[MET].to_numpy() - m[[i + "_control" for i in MET]].to_numpy()
        ds.append(
            m[["domain", "seed", "panel", "cohort", "machines", *MET]].assign(
                contrast=f"{method} minus {v}/{k}"
            )
        )
    delta = pd.concat(ds, ignore_index=True)
    delta.to_csv(D / "paired.csv", index=False)
    for metric in MET:
        rows = []
        for (p, c, label), g in delta.groupby(
            ["panel", "cohort", "contrast"], sort=False
        ):
            rows.append(
                [p + " / " + c, label, *[fmt(g[g.domain == d][metric]) for d in DOM]]
            )
        render(
            md,
            tex,
            "Matched differences — " + metric.replace("_", "-"),
            pd.DataFrame(rows, columns=["Panel / cohort", "Contrast", *LABEL]),
        )
    (D / "TABLES.md").write_text("\n".join(md).rstrip() + "\n", encoding="utf8")
    (D / "tables.tex").write_text("\n".join(tex), encoding="utf8")


if __name__ == "__main__":
    build()
