"""Paper tables from sealed metrics. Macro-average machines within each matched seed."""

from pathlib import Path
import pandas as pd
import numpy as np
from build_normal_evidence import M, formatted, summarize

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/experiments"
OUT = DOC / "structured_innovation"
PRE = DOC / "protected_peer_state"
KEY = ["task", "seed", "start", "stop", "positives", "panel"]


def domain(t):
    return t.task.where(~t.task.str.startswith("machine"), "SMD")


def table(t, name, pretty=None):
    t.to_csv(OUT / (name + ".csv"), index=False)
    u = (t if pretty is None else pretty).copy()
    if "domain" in u:
        u.domain = u.domain.replace({"SWAT": "SWaT"})
    (OUT / (name + ".md")).write_text(
        u.to_markdown(index=False, floatfmt=".5f") + "\n", encoding="utf-8"
    )
    (OUT / (name + ".tex")).write_text(
        u.to_latex(index=False, float_format="%.5f", escape=True), encoding="utf-8"
    )


def main():
    t = pd.read_csv(OUT / "entity.csv")
    old = pd.read_csv(PRE / "entity.csv").query("variant=='protected_peer'").copy()
    assert not t.duplicated(KEY + ["name"]).any() and t.check.max() < 1e-10
    elig = set(t.query("name=='F'").task)
    assert len(elig) == 12 and elig == set(old.query("name=='F'").task)
    ids = pd.read_csv(OUT / "identities.csv")
    archive = pd.read_csv(PRE / "asset_manifest.csv").query("variant=='protected_peer'")
    matched = ids.merge(
        archive, on=["seed", "task", "init", "parent", "plan"], validate="one_to_one"
    )
    assert len(matched) == 126 and (matched.input == matched.numeric).all()
    t["domain"] = domain(t)
    old["domain"] = domain(old)
    public = summarize(t.query("panel=='public' and name=='Z'")).assign(
        rights="TEP + HAI normal, target scaler only",
        availability="At eight-point block end",
        model="Structured innovation",
    )
    ref = pd.read_csv(PRE / "table1_public.csv")
    ref = ref[~ref.model.isin(["four-coordinate summary", "uniform peers"])]
    pub = pd.concat([public, ref], ignore_index=True)[ref.columns]
    table(pub, "table1_public", formatted(pub))
    struct = summarize(t[t.panel == "public"])
    struct["intervention"] = struct.model.map(
        {
            "Z": "source-selected normal fit, adaptive precision and bounded test",
            "NLL": "same selected weights, joint NLL readout",
            "time": "matched normal-source fit, fixed time precision direction",
            "fourier": "matched normal-source fit, fixed Fourier precision direction",
            "parent_edges": "matched normal-source fit, inherited propagation only",
            "initial": "same protected parent, analytic propagation before new corrections",
        }
    )
    assert struct.intervention.notna().all()
    table(struct, "table3_structure", formatted(struct))
    q = t.query("panel=='query'").copy()
    old = old.query(
        "panel=='query' and name in ['Z','replay','F','N','normal_support','random_F']"
    ).copy()
    assert set(old[KEY].itertuples(index=False, name=None)) == set(
        q[KEY].itertuples(index=False, name=None)
    )
    old["name"] = "parent " + old.name
    q = pd.concat([q, old], ignore_index=True)
    rights = {
        "Z": "normal source",
        "replay": "mixed FIT with ordinary source replay",
        "N": "known-normal target FIT and source replay",
        "random_Z": "random project networks; legal preprocessing and normal stats",
        "F": "one supported event and normal support",
        "random_F": "same support; random project networks and source replay",
        "normal_support": "normal support and source replay",
    }
    panels = []
    pairs = []
    for cohort, s in (
        (
            "all",
            q[
                q.name.isin(
                    ["Z", "replay", "N", "parent Z", "parent replay", "parent N"]
                )
            ],
        ),
        ("support eligible", q[q.task.isin(elig)]),
    ):
        su = summarize(s).assign(cohort=cohort)
        su["rights"] = su.model.str.replace("parent ", "").map(rights)
        assert (
            su[su.domain == "SMD"].entities == (28 if cohort == "all" else 10)
        ).all()
        panels.append(su)
        comparisons = [
            ("replay", "Z"),
            ("N", "Z"),
            ("Z", "parent Z"),
            ("replay", "parent replay"),
        ]
        if cohort == "support eligible":
            comparisons += [
                ("normal_support", "Z"),
                ("F", "Z"),
                ("F", "normal_support"),
                ("F", "random_F"),
                ("random_F", "random_Z"),
                ("random_Z", "Z"),
                ("F", "parent F"),
            ]
        for a, b in comparisons:
            da = s[s.name == a].set_index(KEY)[M]
            db = s[s.name == b].set_index(KEY)[M]
            assert set(da.index) == set(db.index)
            d = (da - db).reset_index().assign(name=a + " minus " + b, cohort=cohort)
            d["domain"] = domain(d)
            pairs.append(d)
    df = pd.concat(panels)
    table(df, "table2_target", formatted(df))
    ds = pd.concat(pairs, ignore_index=True)
    ds.to_csv(OUT / "paired_entity.csv.gz", index=False)
    delta = pd.concat([summarize(g).assign(cohort=k) for k, g in ds.groupby("cohort")])
    table(delta, "paired", formatted(delta))
    pubf = t.query("panel=='public' and name=='Z'").set_index(KEY)[M]
    par = (
        pd.read_csv(PRE / "entity.csv")
        .query("panel=='public' and variant=='protected_peer'")
        .set_index(KEY)[M]
    )
    assert set(pubf.index) == set(par.index)
    vp = (pubf - par).reset_index().assign(name="public Z minus parent", cohort="all")
    vp["domain"] = domain(vp)
    vp.to_csv(OUT / "paired_public_entity.csv", index=False)
    smd = (
        pd.concat([ds, vp])
        .query("domain=='SMD'")
        .groupby(["name", "cohort", "task"])
        .AP.mean()
    )
    rows = []
    for (name, cohort), v in smd.groupby(level=[0, 1]):
        pos = v.clip(lower=0)
        rows.append(
            dict(
                contrast=name,
                cohort=cohort,
                n=len(v),
                wins=(v > 0).sum(),
                ties=(v == 0).sum(),
                losses=(v < 0).sum(),
                mean=v.mean(),
                median=v.median(),
                top3_positive_share=pos.nlargest(3).sum() / pos.sum()
                if pos.sum()
                else np.nan,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "smd_spread.csv", index=False)
    core = pd.concat([pd.read_csv(OUT / f) for f in ("core.csv", "fresh.csv")])
    assert core.groupby("arm").seed.nunique().eq(3).all()
    g = core.groupby(
        ["arm", "bank", "contrast", "end", "state", "stat", "seed"]
    ).auc.mean()
    g = g.groupby(level=list(range(6))).agg(["mean", "std"]).reset_index()
    g.to_csv(OUT / "mechanism_summary.csv", index=False)
    table(
        g.query(
            "end==191 and arm in ['adaptive','parent_edges'] and stat in ['local','system'] and bank!='resampled'"
        ),
        "table3_mechanism",
    )
    ch = pd.read_csv(OUT / "chain.csv")
    ch = (
        ch.groupby(["bank", "law", "contrast", "stat", "seed"])
        .auc.mean()
        .groupby(level=[0, 1, 2, 3])
        .mean()
        .unstack()
        .reset_index()
    )
    table(ch, "four_cells")
    ap = pd.concat([pd.read_csv(p) for p in OUT.glob("adapt_probe_*.csv.gz")])
    assert ap.seed.nunique() == 3
    ap["domain"] = domain(ap)
    ap.loc[ap.init == "random", "mode"] = (
        "random_" + ap.loc[ap.init == "random", "mode"]
    )
    keys = ["domain", "init", "mode", "bank", "contrast", "end"]
    group = (
        ap.groupby(keys + ["task", "seed"])[["local", "system"]]
        .mean()
        .groupby(level=keys + ["seed"])
        .mean()
        .groupby(level=keys)
    )
    group.mean().join(group.std().add_suffix("_sd")).to_csv(
        OUT / "adapt_mechanisms.csv"
    )


if __name__ == "__main__":
    main()
