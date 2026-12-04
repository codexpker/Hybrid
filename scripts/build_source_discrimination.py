"""Paired one-seed source-objective and retention experiments, complete device macro means."""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/experiments/source_discrimination"
M = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]


def write(t, name):
    t.to_csv(OUT / (name + ".csv"), index=False)
    u = t.copy()
    if all(m in u for m in M) and any(m + "_sd" in u for m in M):
        for m in M:
            sd = m + "_sd"
            if sd in u:
                u[m] = [
                    f"{a:.6f} \u00b1 {b:.6f}" if pd.notna(b) else f"{a:.6f} \u00b1 NA"
                    for a, b in zip(u[m], u[sd])
                ]
        u = u.drop(columns=[m + "_sd" for m in M if m + "_sd" in u])
    if "domain" in u:
        u.domain = u.domain.replace({"SWAT": "SWaT"})
    (OUT / (name + ".md")).write_text(
        u.fillna("NA").to_markdown(index=False, floatfmt=".6f") + "\n", encoding="utf-8"
    )
    (OUT / (name + ".tex")).write_text(
        u.to_latex(index=False, float_format="%.6f", escape=True, na_rep="NA"),
        encoding="utf-8",
    )


def main():
    t = pd.read_csv(OUT / "entity.csv")
    assert set(t.seed) == {2025} and t.task.nunique() == 30
    assert not t.duplicated(["task", "variant", "name", "panel"]).any()
    assert t.check.max() < 1e-10
    t["domain"] = t.task.where(~t.task.str.startswith("machine"), "SMD")
    t["arm"] = t.variant
    for panel, name in [("public", "table1_public"), ("query", "table2_query")]:
        u = (
            t[t.panel == panel]
            .groupby(["domain", "arm", "name"])[M]
            .mean()
            .reset_index()
        )
        u["entities"] = u.domain.map({"PSM": 1, "SWAT": 1, "SMD": 28})
        u["training_seeds"] = 1
        for m in M:
            u[m + "_sd"] = np.nan
        write(u, name)
    initial = (
        pd.read_csv(ROOT / "docs/experiments/protected_peer_state/entity.csv")
        .query(
            "variant=='protected_peer' and seed==2025 and name=='Z' and panel=='query'"
        )
        .copy()
    )
    initial["domain"] = initial.task.where(
        ~initial.task.str.startswith("machine"), "SMD"
    )
    ref = initial.groupby("domain")[M].mean().reset_index()
    ref["arm"] = "working parent 2025"
    ref["name"] = "initial_Z"
    ref["entities"] = ref.domain.map({"PSM": 1, "SWAT": 1, "SMD": 28})
    ref["training_seeds"] = 1
    current = pd.read_csv(OUT / "table2_query.csv")
    write(
        pd.concat([current, ref], ignore_index=True, sort=False), "query_with_initial"
    )
    key = ["task", "start", "stop", "positives"]
    q = t[t.panel == "query"]
    wide = q.pivot(index=key, columns=["arm", "name"], values=M)
    pairs = [
        ("source B minus A Z", ("B", "Z"), ("A", "Z")),
        ("source G minus A Z", ("G", "Z"), ("A", "Z")),
        ("A ordinary minus Z", ("A", "ordinary"), ("A", "Z")),
        ("A retention minus ordinary", ("A", "retain"), ("A", "ordinary")),
        ("B ordinary minus Z", ("B", "ordinary"), ("B", "Z")),
        ("B retention minus ordinary", ("B", "retain"), ("B", "ordinary")),
        ("B retention minus Z", ("B", "retain"), ("B", "Z")),
        ("G ordinary minus Z", ("G", "ordinary"), ("G", "Z")),
        ("G retention minus ordinary", ("G", "retain"), ("G", "ordinary")),
        ("G retention minus Z", ("G", "retain"), ("G", "Z")),
        ("B minus A ordinary", ("B", "ordinary"), ("A", "ordinary")),
        ("B minus G retention", ("B", "retain"), ("G", "retain")),
    ]
    rows = []
    for name, a, b in pairs:
        u = pd.DataFrame({m: wide[(m, *a)] - wide[(m, *b)] for m in M}).reset_index()
        u["contrast"] = name
        rows.append(u)
    u = pd.concat(rows)
    u["domain"] = u.task.where(~u.task.str.startswith("machine"), "SMD")
    write(u, "paired_entity")
    write(u.groupby(["domain", "contrast"])[M].mean().reset_index(), "paired")
    interaction = pd.DataFrame(
        {
            m: (wide[(m, "B", "retain")] - wide[(m, "B", "ordinary")])
            - (wide[(m, "A", "retain")] - wide[(m, "A", "ordinary")])
            for m in M
        }
    ).reset_index()
    interaction["domain"] = interaction.task.where(
        ~interaction.task.str.startswith("machine"), "SMD"
    )
    write(interaction, "interaction_entity")
    write(interaction.groupby("domain")[M].mean().reset_index(), "interaction")
    spread = []
    for contrast, g in u[u.domain == "SMD"].groupby("contrast"):
        d = g.AP
        spread.append(
            dict(
                contrast=contrast,
                n=len(d),
                wins=int((d > 0).sum()),
                ties=int((d == 0).sum()),
                losses=int((d < 0).sum()),
                median=d.median(),
                mean=d.mean(),
            )
        )
    write(pd.DataFrame(spread), "smd_spread")
    mech = pd.read_csv(OUT / "mechanism.csv")
    mech["domain"] = mech.task.where(~mech.task.str.startswith("machine"), "SMD")
    write(
        mech.groupby(["domain", "arm", "mode", "bank", "stat", "contrast"])
        .auc.mean()
        .reset_index(),
        "table3_mechanism",
    )
    write(
        mech.groupby(
            ["domain", "arm", "mode", "bank", "stat", "contrast", "lag", "noise"]
        )
        .auc.mean()
        .reset_index(),
        "mechanism_strata",
    )
    reference = pd.read_csv(OUT / "parent_mechanism.csv")
    write(
        reference.groupby(["bank", "contrast"]).system_auc.mean().reset_index(),
        "parent_mechanism_summary",
    )
    retention = pd.read_csv(OUT / "source_retention.csv")
    retention["domain"] = retention.task.where(
        ~retention.task.str.startswith("machine"), "SMD"
    )
    write(
        retention.groupby(["domain", "arm", "mode", "source", "kind"])[
            ["normal_nll", "difference", "win"]
        ]
        .mean()
        .reset_index(),
        "source_retention_summary",
    )
    parent = (
        pd.read_csv(ROOT / "docs/experiments/protected_peer_state/entity.csv")
        .query(
            "variant=='protected_peer' and seed==2025 and name=='Z' and panel=='public'"
        )
        .copy()
    )
    parent["domain"] = parent.task.where(~parent.task.str.startswith("machine"), "SMD")
    refs = parent.groupby("domain")[M].mean().reset_index()
    refs["arm"] = "working parent 2025"
    refs["name"] = "Z"
    refs["entities"] = refs.domain.map({"PSM": 1, "SWAT": 1, "SMD": 28})
    refs["training_seeds"] = 1
    pub = pd.read_csv(OUT / "table1_public.csv")
    pub = pd.concat([pub, refs], ignore_index=True)
    pub["training"] = pub.arm.map(
        {
            "A": "source normal continuation, target scaler only",
            "B": "source normal + relation proxy labels, target scaler only",
            "G": "source normal + generic proxy labels, target scaler only",
            "working parent 2025": "archived source normal, target scaler only",
        }
    )
    pub["availability"] = "eight-point block end"
    external = pd.read_csv(
        ROOT / "docs/experiments/protected_peer_state/table1_public.csv"
    )
    external = external[
        external.model.isin(
            ["LEFT", "CATCH", "DADA", "TimeRCD", "PCA", "Level deviation", "official"]
        )
    ]
    external = external.rename(
        columns={"model": "arm", "rights": "training", "seeds": "training_seeds"}
    )
    write(
        pd.concat([pub, external], ignore_index=True, sort=False), "public_comparison"
    )
    print("all30 tasks, single development seed, complete matched tables")


if __name__ == "__main__":
    main()
