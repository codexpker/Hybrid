"""Render matched physical-readout results without pooling machines or controlled records."""

from pathlib import Path
import numpy as np
import pandas as pd
from build_normal_reference import fmt, MET, DOM, LABEL
from build_anchored_receiver import render

D = Path(__file__).resolve().parents[1] / "docs/experiments/relation_residual_scale"


def build():
    new = pd.read_csv(D / "entity.csv")
    new["method"] = new.variant + "_" + new.name
    prev = pd.read_csv(D.parent / "anchored_receiver/entity.csv")
    prev = prev[
        (prev.panel == "public")
        & (prev.name == "Z")
        & prev.variant.isin(["endpoint", "joint"])
    ]
    prev["method"] = "anchored_" + prev.variant
    old = pd.read_csv(D.parent / "receiver_conditional/entity.csv")
    old = old[
        (old.panel == "public") & (old.name == "Z") & (old.variant == "simple")
    ].assign(method="persistence")
    df = pd.concat([new, prev, old])
    assert df.groupby("task")[["start", "stop", "positives"]].nunique().max().max() == 1
    df["domain"] = np.where(df.task.str.startswith("machine-"), "SMD", df.task)
    g = df.groupby(["method", "domain", "seed"])
    means = g[MET].mean().assign(entities=g.task.nunique()).reset_index()
    assert (means.entities == np.where(means.domain == "SMD", 28, 1)).all()
    means.to_csv(D / "seed_macro.csv", index=False)
    ext = pd.read_csv(D.parent / "native_fraction/external.csv")
    ext["method"] = ext.method.str.replace(r"CATCH_\d+", "CATCH", regex=True)
    paper = pd.concat([means, ext], ignore_index=True)
    methods = [
        ("Pretrained", "Official TimeRadar", "official"),
        ("Pretrained", "DADA", "DADA"),
        ("Pretrained", "TimeRCD", "TimeRCD"),
        ("Normal statistics", "Level deviation", "Level deviation"),
        ("Target normal", "LEFT", "LEFT"),
        ("Target normal", "CATCH", "CATCH"),
        ("Target normal", "PCA", "PCA"),
        ("Source normal FIT", "Constrained persistence", "persistence"),
        ("Source normal", "Anchored decoupled", "anchored_endpoint"),
        ("Source normal", "Anchored joint NLL", "anchored_joint"),
        ("Source normal", "Receiver mean and network precision", "endpoint_network"),
        ("Source normal", "Same mean and simple precision", "endpoint_simple"),
        ("Source normal", "Same mean and relation scale", "endpoint_conditional"),
        (
            "Source normal",
            "Time-coordinate parent and relation scale",
            "time_conditional",
        ),
    ]
    md = [
        "# Public detector comparisons",
        "",
        "Public common endpoints only. Columns give raw metrics, as the mean ± sample SD over three paired network seeds after equal averaging of all 28 SMD machines. PSM and SWaT each have one series. Archived fixed or single-run baselines have no seed SD. External training rights and context differ. New receiver scores become available at the last observation of the eight-point block.",
        "",
    ]
    tex = []
    for met in MET:
        rows = []
        for perm, name, key in methods:
            a = paper[paper.method == key]
            assert len(a)
            rows.append([perm, name, *[fmt(a[a.domain == d][met]) for d in DOM]])
        render(
            md,
            tex,
            "Public detection — " + met.replace("_", "-"),
            pd.DataFrame(rows, columns=["Training", "Detector", *LABEL]),
        )
    pairs = []
    for a, b in [
        ("endpoint_conditional", "endpoint_network"),
        ("endpoint_conditional", "endpoint_simple"),
        ("endpoint_simple", "endpoint_network"),
        ("endpoint_simple", "persistence"),
        ("endpoint_conditional", "persistence"),
        ("endpoint_conditional", "time_conditional"),
    ]:
        left = df[df.method == a]
        keys = ["domain", "task"] if b == "persistence" else ["domain", "task", "seed"]
        m = left.merge(
            df[df.method == b][keys + MET],
            on=keys,
            suffixes=("", "_control"),
            validate="many_to_one",
        )
        assert len(m) == 90
        m[MET] = m[MET].to_numpy() - m[[i + "_control" for i in MET]].to_numpy()
        pairs.append(
            m[["task", "domain", "seed", "start", "stop", "positives", *MET]].assign(
                contrast=a + " minus " + b
            )
        )
    paired = pd.concat(pairs)
    paired.to_csv(D / "paired_entities.csv", index=False)
    delta = paired.groupby(["domain", "seed", "contrast"])[MET].mean().reset_index()
    delta.to_csv(D / "paired_seeds.csv", index=False)
    for met in MET:
        rows = [
            [c, *[fmt(g[g.domain == d][met]) for d in DOM]]
            for c, g in delta.groupby("contrast", sort=False)
        ]
        frame = pd.DataFrame(rows, columns=["Contrast", *LABEL])
        frame.insert(0, "Panel", "Public")
        render(md, tex, "Paired differences — " + met.replace("_", "-"), frame)
    (D / "TABLES.md").write_text("\n".join(md).rstrip() + "\n", encoding="utf8")
    (D / "tables.tex").write_text("\n".join(tex), encoding="utf8")
    auc = pd.read_csv(D / "probe_auc.csv")
    auc.groupby(
        ["model", "seed", "contrast", "readout"]
    ).auc.mean().reset_index().to_csv(D / "probe_seeds.csv", index=False)
    trace = pd.read_csv(D / "trace.csv.gz")
    cols = [
        "rms",
        "effective_precision",
        "energy",
        "local",
        "raw_rank",
        "rank",
        "in_top",
        "self_contribution",
        "other_contribution",
        "system",
        "change_vs_clean",
        "change_vs_propagated",
    ]
    trace.groupby(["model", "seed", "lag", "noise", "view"])[cols].mean().to_csv(
        D / "trace_summary.csv"
    )


if __name__ == "__main__":
    build()
