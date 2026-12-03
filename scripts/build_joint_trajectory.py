"""Rebuild all manuscript tables from the sealed entity and mechanism CSVs."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments"
OUT = ROOT / "joint_trajectory"
OLD = ROOT / "receiver_response_gap"
M = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
SEEDS = {2025, 2026, 2027}


def main():
    df = pd.read_csv(OUT / "entity.csv")
    df["method"] = np.where(df.variant == "full", df.name, df.variant)
    df["domain"] = np.where(df.task.str.startswith("machine"), "SMD", df.task)
    old = pd.read_csv(OLD / "entity.csv").query(
        "variant=='envelope_full' and init=='source' and name=='Z'"
    )
    keys = ["task", "seed", "panel", "start", "stop", "positives"]
    assert len(df.merge(old[keys], on=keys, validate="many_to_one")) == len(df)
    eligible = set(
        pd.read_csv(OLD / "support_eligibility.csv").query("F=='available'").task
    ) | {"PSM", "SWAT"}
    assert len(eligible) == 12 and set(df.query("name=='F'").task) == eligible
    assert (
        set(df.query("panel=='query' and name=='U'").task) == set(df.task)
        and len(set(df.task)) == 30
    )
    assert set(df.seed) == SEEDS
    rows = []
    for (model, panel), sub in df.groupby(["method", "panel"]):
        for cohort in ["all"] if panel == "public" else ["all", "eligible"]:
            sub2 = sub if cohort == "all" else sub[sub.task.isin(eligible)]
            if cohort == "all" and panel == "query" and set(sub2.task) != set(df.task):
                continue
            for (domain, seed), s in sub2.groupby(["domain", "seed"]):
                n = (28 if cohort == "all" else 10) if domain == "SMD" else 1
                assert len(s) == s.task.nunique() == n
                rows.append(
                    dict(
                        model=model,
                        domain=domain,
                        seed=seed,
                        cohort=cohort,
                        panel=panel,
                        entities=n,
                        **s[M].mean().to_dict(),
                    )
                )
    macro = pd.DataFrame(rows)
    macro.to_csv(OUT / "seed_macro.csv", index=False)
    g = macro.groupby(["model", "domain", "panel", "cohort", "entities"])
    tab = g[M].mean().join(g[M].std().add_suffix("_sd")).reset_index()
    tab["seeds"] = 3
    archived = pd.read_csv(OLD / "table1.csv").rename(
        columns={"method": "model", "n": "seeds"}
    )
    archived["entities"] = np.where(archived.domain == "SMD", 28, 1)
    public = tab.query(
        "panel=='public' and model in ['Z','independent_marginals']"
    ).assign(rights="Normal sources / target scaler; block end")
    published = pd.concat([archived, public], ignore_index=True)
    provenance = pd.read_csv(ROOT / "timeradar_history_paper" / "public_entity.csv")
    timing = provenance.groupby("method").timing.first()
    permissions = provenance.groupby("method").permission.first()
    published["availability"] = published.model.map(timing).fillna(
        "Last observation of eight-point block"
    )
    published["rights"] = published.model.map(permissions).fillna(published.rights)
    published["label"] = published.label.fillna(
        published.model.map(
            {
                "Z": "Joint normal trajectory",
                "independent_marginals": "Product of receiver marginals",
            }
        )
    )
    t2 = tab.query("panel=='query'").copy()
    t2["rights"] = t2.model.map(
        {
            "Z": "Frozen source",
            "U": "Mixed U + replay",
            "replay": "Ordinary U + replay",
            "F": "Fixed event + normal support + replay",
            "random_F": "Initial network / fixed event + normal support + replay",
            "normal_support": "Normal support + replay",
        }
    )
    t3 = tab.query("panel=='public'").copy()
    t3["rights"] = "Normal sources / target scaler; block end"
    panels = [("table1", published), ("table2", t2), ("table3", t3)]
    text = [
        "# Joint trajectory comparisons",
        "",
        "Four metrics use raw 0–1 units. Each SMD row first averages machines within a seed. Dispersion is the sample SD of the matched training seeds. A single archived endpoint has no seed SD. All scores use the stated panel and release time.",
        "",
    ]
    tex = []
    for title, t in panels:
        cols = ["model", "rights", "domain", "entities", "seeds"] + (
            ["cohort"] if title == "table2" else []
        )
        if title == "table1":
            cols = [
                "model",
                "label",
                "rights",
                "availability",
                "domain",
                "entities",
                "seeds",
            ]
        t = t[cols + M + [k + "_sd" for k in M]]
        t.to_csv(OUT / (title + ".csv"), index=False)
        view = t[cols].copy()
        for m in M:
            view[m] = [
                f"{a:.4f} ± {b:.4f}" if pd.notna(b) else f"{a:.4f}"
                for a, b in zip(t[m], t[m + "_sd"])
            ]
        text += ["## " + title, "", view.to_markdown(index=False), ""]
        tex.append(view.to_latex(index=False, escape=True))
    p = df[keys + ["domain", "method"] + M].copy()
    old2 = old[keys + M].assign(method="archived_receiver")
    old2["domain"] = np.where(old2.task.str.startswith("machine"), "SMD", old2.task)
    p = pd.concat([p, old2], ignore_index=True)
    contrasts = []
    for panel, left, right in [
        ("public", "Z", k)
        for k in [
            "archived_receiver",
            "independent_marginals",
            "uniform_prior",
            "time_encoding",
            "time_precision",
        ]
    ] + [
        ("query", l, r)
        for l, r in [
            ("U", "Z"),
            ("U", "replay"),
            ("replay", "Z"),
            ("F", "Z"),
            ("normal_support", "Z"),
            ("F", "normal_support"),
            ("F", "random_F"),
        ]
    ]:
        paired = p.query("panel==@panel and method==@left").merge(
            p.query("panel==@panel and method==@right"),
            on=keys + ["domain"],
            suffixes=("_l", "_r"),
            validate="one_to_one",
        )
        paired["contrast"] = left + " minus " + right
        for k in M:
            paired[k] = paired[k + "_l"] - paired[k + "_r"]
        contrasts.append(paired[keys + ["contrast", "domain"] + M])
    pairs = pd.concat(contrasts, ignore_index=True)
    pairs.to_csv(OUT / "paired_entities.csv", index=False)
    pieces = []
    for cohort in ["all", "eligible"]:
        v = (
            pairs
            if cohort == "all"
            else pairs[pairs.task.isin(eligible) & (pairs.panel == "query")]
        )
        a = v.groupby(["panel", "domain", "contrast", "seed"])[M].mean().reset_index()
        a["cohort"] = cohort
        a["entities"] = v.groupby(["panel", "domain", "contrast", "seed"]).size().values
        if cohort == "all":
            a = a[
                ~a.contrast.isin(
                    [
                        "F minus Z",
                        "F minus normal_support",
                        "F minus random_F",
                        "normal_support minus Z",
                    ]
                )
            ]
        pieces.append(a)
    dd = pd.concat(pieces, ignore_index=True)
    dd.to_csv(OUT / "paired_seeds.csv", index=False)
    dg = dd.groupby(["cohort", "domain", "panel", "contrast", "entities"])
    dg[M].mean().join(dg[M].std().add_suffix("_sd")).to_csv(OUT / "contrasts.csv")
    devices = (
        pairs.query("domain=='SMD'").groupby(["panel", "contrast", "task"])[M].mean()
    )
    distribution = []
    for (panel, k), s in devices.groupby(level=[0, 1]):
        ag = s.AP
        distribution.append(
            dict(
                panel=panel,
                contrast=k,
                n=len(ag),
                mean=ag.mean(),
                median=ag.median(),
                wins=(ag > 0).sum(),
                ties=(ag == 0).sum(),
                losses=(ag < 0).sum(),
                largest_abs_share=ag.abs().max() / ag.abs().sum()
                if ag.abs().sum()
                else np.nan,
            )
        )
    pd.DataFrame(distribution).to_csv(OUT / "device_distribution.csv", index=False)
    probe = pd.read_csv(OUT / "probe.csv")
    new = (
        probe.groupby(["bank", "family", "end", "contrast", "unit", "seed"])
        .auc.mean()
        .reset_index()
    )
    g = new.groupby(["bank", "family", "end", "contrast", "unit"]).auc
    summary = g.agg(["mean", "std"]).reset_index()
    summary.to_csv(OUT / "mechanism.csv", index=False)
    text += [
        "## Controlled records",
        "",
        "Response rows average the six fixed lag/noise settings inside each seed. Local uses the known affected receiver only for this diagnostic. The deployed score always includes all variables.",
        "",
        summary.round(4).to_markdown(index=False),
        "",
    ]
    tex.append(summary.round(4).to_latex(index=False, escape=True))
    (OUT / "TABLES.md").write_text("\n".join(text), encoding="utf-8")
    (OUT / "tables.tex").write_text("\n\n".join(tex), encoding="utf-8")


if __name__ == "__main__":
    main()
