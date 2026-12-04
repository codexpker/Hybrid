"""Paired one-seed source-objective and retention experiments, complete device macro means."""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/experiments/source_discrimination"
M = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]


def write(t, name, *, explicit_na=False):
    t.to_csv(OUT / (name + ".csv"), index=False)
    u = t.copy()
    if all(m in u for m in M) and any(m + "_sd" in u for m in M):
        for m in M:
            sd = m + "_sd"
            if sd in u:
                u[m] = [
                    (
                        "NA"
                        if explicit_na and pd.isna(a)
                        else f"{a:.6f} \u00b1 {b:.6f}"
                        if pd.notna(b)
                        else f"{a:.6f} \u00b1 NA"
                    )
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


def dose_tables():
    d = OUT / "dose"
    if not (d / "source_validation.csv").exists():
        return
    t = pd.read_csv(d / "source_validation.csv")
    selected = (
        pd.read_csv(d / "source_manifest.csv").set_index("arm").selected.to_dict()
    )
    t["step"] = t.state.map(
        lambda s: 0
        if s == "initial"
        else int(selected[s[0]])
        if s.endswith("selected")
        else int(s.split("_")[1])
    )
    t["training_seeds"] = 1
    write(
        t[
            [
                "state",
                "step",
                "role",
                "domain",
                "normal_n",
                "pair_n",
                "difference_mean",
                "difference_median",
                "difference_q05",
                "difference_q95",
                "paired_win",
                "system_auc",
                "pair_loss",
                "training_seeds",
            ]
        ],
        "dose_pair_learning",
    )
    n = t.query("role=='select'").copy()
    ref = n.query("state=='initial'").set_index("domain").normal_score_mean
    scale = float(pd.read_json(d / "calibration.json", typ="series")["scale"])
    n["normal_excess"] = n.normal_score_mean - n.domain.map(ref)
    n["individual_within_0_1a"] = n.normal_excess <= 0.1 * scale
    mean_excess = n.groupby("state").normal_excess.mean()
    n["original_balanced_eligibility"] = n.state.map(mean_excess) <= 0.1 * scale
    write(
        n[
            [
                "state",
                "step",
                "domain",
                "normal_n",
                "normal_score_mean",
                "normal_score_q99",
                "normal_mse_mean",
                "normal_level_mse_mean",
                "normal_shape_mse_mean",
                "normal_innovation_variance_mean",
                "normal_geometric_precision_mean",
                "normal_excess",
                "individual_within_0_1a",
                "original_balanced_eligibility",
            ]
        ],
        "dose_normal_risk",
    )
    z = pd.read_csv(d / "interventions.csv")
    z["weighted_gradient_ratio"] = (
        z.coefficient * z.pair_gradient_norm / z.normal_gradient_norm.clip(lower=1e-12)
    )
    a = (
        z.groupby(["arm", "update", "group"])[
            [
                "weighted_gradient_ratio",
                "relative_update_difference",
                "gradient_cosine",
                "update_cosine",
            ]
        ]
        .median()
        .reset_index()
    )
    a["optimizer_states"] = 4
    write(a, "dose_optimizer_effect")
    loc = pd.read_csv(d / "local_pairs.csv")
    write(
        loc[
            [
                "state",
                "role",
                "domain",
                "stat",
                "n",
                "difference_mean",
                "difference_median",
                "difference_q05",
                "difference_q95",
                "paired_win",
                "auc",
            ]
        ],
        "dose_local_pair",
    )
    m = pd.read_csv(d / "mechanism.csv")
    keys = ["state", "bank", "stat", "contrast"]
    u = (
        m.groupby(keys)
        .agg(
            auc=("auc", "mean"),
            strata=("auc", "size"),
            difference=("difference_mean", "mean"),
        )
        .reset_index()
    )
    u["samples_per_view_per_stratum"] = 96
    u["training_seeds"] = 1
    write(u, "dose_mechanism_summary")
    # Preserve each lag and noise instead of replacing the strata by a macro number.
    write(m, "dose_mechanism_strata")


def c880_tables():
    d = OUT / "c880"
    if not (d / "entity.csv").exists():
        return
    t = pd.read_csv(d / "entity.csv")
    assert set(t.seed) == {2025} and t.task.nunique() == 30 and len(t) == 150
    assert not t.duplicated(["task", "name", "panel"]).any()
    t["domain"] = t.task.where(~t.task.str.startswith("machine-"), "SMD")

    def macro(u):
        g = u.groupby(["domain", "name"])[M].mean().reset_index()
        g["entities"] = g.domain.map({"PSM": 1, "SWAT": 1, "SMD": 28})
        g["training_seeds"] = 1
        for m in M:
            g[m + "_sd"] = np.nan
        return g

    pub = macro(t[t.panel == "public"])
    pub["arm"] = "C880"
    pub["training"] = "source high-dose relation learning; existing target scaler only"
    pub["availability"] = "eight-point block end"
    oldpub = pd.read_csv(OUT / "public_comparison.csv")
    public = pd.concat([pub, oldpub], ignore_index=True, sort=False)
    public["requested_entities"] = public.entities
    public.loc[
        public[M].isna().all(axis=1) & (public.training_seeds == 0), "entities"
    ] = 0
    public["archive_arm"] = public.arm
    public["arm"] = public.arm.replace({"official": "TimeRadar (official pretrained)"})
    public["permission_group"] = public.archive_arm.map(
        {
            "C880": "shared source",
            "A": "shared source",
            "B": "shared source",
            "G": "shared source",
            "working parent 2025": "shared source",
            "official": "external pretrained",
            "DADA": "external pretrained",
            "TimeRCD": "external pretrained",
            "LEFT": "target-normal train",
            "CATCH": "target-normal train",
            "PCA": "target-normal train",
            "Level deviation": "normal-statistics",
        }
    )
    write(public, "c880_public_comparison", explicit_na=True)
    write(
        public[
            [
                "domain",
                "arm",
                "permission_group",
                *M,
                *[m + "_sd" for m in M],
                "entities",
                "training_seeds",
            ]
        ],
        "c880_public_table",
        explicit_na=True,
    )
    write(
        public[
            ["arm", "archive_arm", "permission_group", "training", "availability"]
        ].drop_duplicates(),
        "c880_method_permissions",
    )
    q = t[t.panel == "query"].copy()
    current = macro(q)
    current["arm"] = "C880"
    current["training"] = current.name.map(
        {
            "Z": "source C880; target scaler only",
            "ordinary": "mixed target FIT + normal source replay; full network",
            "retain": "mixed target FIT + normal source replay + effective-dose source task; full network",
            "S": "source-only continuation from C880; no target training",
        }
    )
    a = (
        pd.read_csv(OUT / "entity.csv")
        .query("variant=='A' and panel=='query' and name in ['Z','ordinary']")
        .copy()
    )
    a["domain"] = a.task.where(~a.task.str.startswith("machine-"), "SMD")
    ag = macro(a)
    ag["arm"] = "normal A"
    ag["training"] = ag.name.map(
        {
            "Z": "normal source continuation; target scaler only",
            "ordinary": "mixed target FIT + normal source replay; full network",
        }
    )
    parent = (
        pd.read_csv(ROOT / "docs/experiments/protected_peer_state/entity.csv")
        .query(
            "variant=='protected_peer' and seed==2025 and panel=='query' and name in ['Z','U']"
        )
        .copy()
    )
    parent["domain"] = parent.task.where(~parent.task.str.startswith("machine-"), "SMD")
    pg = macro(parent)
    pg["arm"] = "working parent 2025"
    pg["training"] = pg.name.map(
        {
            "Z": "archived working source; target scaler only",
            "U": "historical U with different update permissions; not matched",
        }
    )
    write(
        pd.concat([current, ag, pg], ignore_index=True, sort=False),
        "c880_query_absolute",
    )
    keys = ["task", "start", "stop", "positives"]
    effects = []

    def contrast(label, u, v, panel):
        x = u[keys + M].merge(
            v[keys + M], on=keys, suffixes=("_left", "_right"), validate="one_to_one"
        )
        assert len(x) == 30, (label, len(x))
        out = x[keys].copy()
        for m in M:
            out[m] = x[m + "_left"] - x[m + "_right"]
        out["contrast"] = label
        out["panel"] = panel
        out["domain"] = out.task.where(~out.task.str.startswith("machine-"), "SMD")
        effects.append(out)

    old_parent = pd.read_csv(
        ROOT / "docs/experiments/protected_peer_state/entity.csv"
    ).query("variant=='protected_peer' and seed==2025 and name=='Z'")
    old_a = pd.read_csv(OUT / "entity.csv").query("variant=='A'")
    for panel in ("public", "query"):
        cz = t[(t.panel == panel) & (t.name == "Z")]
        contrast(
            "C Z minus working parent Z",
            cz,
            old_parent[old_parent.panel == panel],
            panel,
        )
        contrast(
            "C Z minus A Z",
            cz,
            old_a[(old_a.panel == panel) & (old_a.name == "Z")],
            panel,
        )
    cz = q[q.name == "Z"]
    co = q[q.name == "ordinary"]
    cr = q[q.name == "retain"]
    cs = q[q.name == "S"]
    for label, u, v in [
        ("C ordinary minus A ordinary", co, a[a.name == "ordinary"]),
        ("C ordinary minus C Z", co, cz),
        ("C retain minus C Z", cr, cz),
        ("C retain minus C ordinary", cr, co),
        ("S minus C Z", cs, cz),
        ("C retain minus S", cr, cs),
        ("C retain minus A ordinary", cr, a[a.name == "ordinary"]),
        ("C retain minus working parent Z", cr, parent[parent.name == "Z"]),
    ]:
        contrast(label, u, v, "query")
    e = pd.concat(effects, ignore_index=True)
    write(e, "c880_paired_entity")
    write(
        e.groupby(["domain", "panel", "contrast"])[M].mean().reset_index(),
        "c880_paired",
    )
    spread = []
    for (panel, label), g in e[e.domain == "SMD"].groupby(["panel", "contrast"]):
        v = g.AP
        pos = v[v > 0].sort_values(ascending=False)
        ab = v.abs().sort_values(ascending=False)
        spread.append(
            dict(
                panel=panel,
                contrast=label,
                entities=len(v),
                mean=v.mean(),
                median=v.median(),
                device_sd=v.std(ddof=1),
                wins=int((v > 0).sum()),
                ties=int((v == 0).sum()),
                losses=int((v < 0).sum()),
                positive_gain_top3_share=pos.head(3).sum() / pos.sum()
                if len(pos)
                else np.nan,
                absolute_change_top3_share=ab.head(3).sum() / ab.sum()
                if ab.sum() > 0
                else np.nan,
                best_device=g.loc[v.idxmax(), "task"],
                best_device_difference=v.max(),
                worst_device=g.loc[v.idxmin(), "task"],
                worst_device_difference=v.min(),
            )
        )
    write(pd.DataFrame(spread), "c880_smd_spread")
    src = pd.read_csv(d / "source_validation.csv")
    src["target_group"] = src.task.where(~src.task.str.startswith("machine-"), "SMD")
    cols = [
        "normal_score_mean",
        "normal_score_q99",
        "normal_mse_mean",
        "normal_innovation_variance_mean",
        "normal_geometric_precision_mean",
        "paired_win",
        "difference_mean",
        "difference_median",
    ]
    sg = src.groupby(["target_group", "mode", "domain"])[cols].mean().reset_index()
    sg["model_endpoints"] = sg.target_group.map(
        {"shared": 1, "PSM": 1, "SWAT": 1, "SMD": 28}
    )
    sg["source_select_windows_per_endpoint"] = 128
    write(sg, "c880_source_cost")
    m = pd.read_csv(d / "mechanism.csv")
    m["target_group"] = m.task.where(~m.task.str.startswith("machine-"), "SMD")
    strata = (
        m.groupby(["target_group", "mode", "bank", "lag", "noise", "stat", "contrast"])
        .agg(auc=("auc", "mean"), model_endpoints=("auc", "size"))
        .reset_index()
    )
    write(strata, "c880_mechanism_strata")
    summary = (
        strata.groupby(["target_group", "mode", "bank", "stat", "contrast"])
        .agg(
            auc=("auc", "mean"),
            strata=("auc", "size"),
            model_endpoints=("model_endpoints", "max"),
        )
        .reset_index()
    )
    write(summary, "c880_mechanism_summary")
    # Keep per-task tail/event data in raw CSV; no threshold is fit here.
    if (d / "optimizer_interventions.csv").exists():
        z = pd.read_csv(d / "optimizer_interventions.csv")
        write(z, "c880_optimizer_effect")



def cross_tables():
    d=OUT/"cross_background"
    if not (d/"entity.csv").exists():return
    t=pd.read_csv(d/"entity.csv")
    t["domain"]=t.task.where(~t.task.str.startswith("machine"),"SMD")
    def emit(frame,name):
        frame.to_csv(d/(name+".csv"),index=False)
        shown=frame.replace({"SWAT":"SWaT"}).fillna("NA")
        (d/(name+".md")).write_text(shown.to_markdown(index=False,floatfmt=".6f")+"\n",encoding="utf-8")
        (d/(name+".tex")).write_text(frame.replace({"SWAT":"SWaT"}).to_latex(index=False,float_format="%.6f",escape=True,na_rep="NA"),encoding="utf-8")
    pub=t.query("panel=='public'").groupby(["domain","variant"])[M].mean().reset_index()
    pub["arm"]=pub.variant.str.replace("cross_","",regex=False)
    pub["entities"]=pub.domain.map({"PSM":1,"SWAT":1,"SMD":28})
    pub["training_seeds"]=1
    pub["training"]="shared true-normal source + declared proxy labels; existing target scaler only"
    pub["availability"]="completed eight-point block end"
    refs=pd.read_csv(OUT/"c880_public_comparison.csv")
    refs=refs[~refs.arm.isin(["B","G"])].copy()
    refs["identity"]="archived method reference; not a loss-only ablation"
    pub["identity"]="new single-logit model"
    pub["requested_entities"]=pub["entities"]
    pub["permission_group"]="shared source with proxy labels"
    cols=["domain","arm",*M,"entities","training_seeds","training","availability","identity"]
    extra=[k for k in ("AP_sd","ROC_AUC_sd","VUS_PR_sd","VUS_ROC_sd","requested_entities","permission_group") if k in refs]
    emit(pd.concat([pub,refs],ignore_index=True)[cols+extra],"table1_public")
    q=t.query("panel=='query' and domain!='SMD'").groupby(["domain","variant","name"])[M].mean().reset_index()
    q["arm"]=q.variant.str.replace("cross_","",regex=False)
    q["entities"]=1;q["training_seeds"]=1
    q["training"]=q.name.map({"Z":"shared source only; target scaler","S":"source-only continuation; no target task",
        "U":"mixed target time pairing + matched source proxy replay"})
    emit(q[["domain","arm","name",*M,"entities","training_seeds","training"]],"table2_query")
    old=pd.read_csv(OUT/"c880_query_absolute.csv").query("domain!='SMD'").copy()
    old["identity"]="archived different detector / permissions; not strict R/G control"
    q["identity"]="current fixed single-logit version"
    emit(pd.concat([q,old],ignore_index=True)[["domain","arm","name",*M,"entities","training_seeds","training","identity"]],"query_with_references")
    pairs=[]
    for domain in ("PSM","SWAT"):
        for arm in ("R","G"):
            v=q[(q.domain==domain)&(q.arm==arm)].set_index("name")
            for a,b in (("U","Z"),("U","S"),("S","Z")):
                pairs.append(dict(domain=domain,contrast=arm+" "+a+" minus "+b,**{m:v.loc[a,m]-v.loc[b,m] for m in M},entities=1,training_seeds=1))
        for mode in ("Z","U","S"):
            r=q[(q.domain==domain)&(q.arm=="R")&(q.name==mode)].iloc[0]
            g=q[(q.domain==domain)&(q.arm=="G")&(q.name==mode)].iloc[0]
            pairs.append(dict(domain=domain,contrast="R minus G "+mode,**{m:r[m]-g[m] for m in M},entities=1,training_seeds=1))
    emit(pd.DataFrame(pairs),"query_pairs")
    z=t.query("panel=='public'").pivot(index="task",columns="variant",values=M)
    p=pd.DataFrame({m:z[m]["cross_R"]-z[m]["cross_G"] for m in M}).reset_index()
    p["domain"]=p.task.where(~p.task.str.startswith("machine"),"SMD")
    emit(p,"public_paired_entity")
    spread=[]
    for metric in M:
        vals=p.query("domain=='SMD'")[metric]
        spread.append(dict(metric=metric,devices=len(vals),mean=vals.mean(),median=vals.median(),
            device_sample_sd=vals.std(ddof=1),wins=int((vals>0).sum()),ties=int((vals==0).sum()),losses=int((vals<0).sum()),
            top3_positive_share=vals.clip(lower=0).nlargest(3).sum()/max(vals.clip(lower=0).sum(),1e-30)))
    emit(pd.DataFrame(spread),"smd_spread")
    emit(t.query("domain=='SMD' and panel=='public'")[["task","variant",*M,"start","stop","positives"]],"smd28_public")
    for name in ("source_metrics","curve"):
        emit(pd.read_csv(d/(name+".csv")),name+"_table")
    mech=pd.read_csv(d/"mechanism.csv")
    emit(mech,"mechanism_strata")
    emit(mech.groupby(["arm","stage","task","bank","kind","scope"])[["AUC","delta_mean","delta_median","weight_positive","weight_negative"]].mean().reset_index(),"table3_mechanism")
    scope=[]
    for domain in ("PSM","SWAT","SMD"):
        for mode in ("public Z","QUERY Z","QUERY U","QUERY S","F","coordinate ablation","extra training seeds"):
            done=(mode in ("public Z","QUERY Z")) or (domain!="SMD" and mode in ("QUERY U","QUERY S"))
            scope.append(dict(domain=domain,comparison=mode,status="executed" if done else "not executed this version",entities=(28 if domain=="SMD" else 1) if done else 0,training_seeds=1 if done else 0))
    emit(pd.DataFrame(scope),"scope")



def correlation_tables():
    d=ROOT/"docs/experiments/innovation_correlation"
    if not (d/"entity.csv").exists():raise FileNotFoundError("Collect the fixed correlated innovation banks first")
    def emit(t,name):
        t.to_csv(d/(name+".csv"),index=False)
        (d/(name+".md")).write_text(t.replace({"SWAT":"SWaT"}).fillna("NA").to_markdown(index=False,floatfmt=".6f")+"\n",encoding="utf-8")
        (d/(name+".tex")).write_text(t.replace({"SWAT":"SWaT"}).to_latex(index=False,float_format="%.6f",escape=True,na_rep="NA"),encoding="utf-8")
    t=pd.read_csv(d/"entity.csv")
    t["domain"]=t.task.where(~t.task.str.startswith("machine"),"SMD")
    pub=t.query("panel=='public'").groupby(["domain","name"])[M].mean().reset_index()
    pub["model"]=pub.name.map({"Z":"correlated innovation Z","off":"same-weight correlation off","shuffle":"same-weight correspondence shuffle"})
    pub["entities"]=pub.domain.map({"PSM":1,"SWAT":1,"SMD":28})
    pub["training_seeds"]=1
    pub["training"]="frozen4c + TEP/HAI normal correlation fit; original target scaler"
    pub["availability"]="completed eight-point block end"
    baseline=pd.read_csv(OUT/"c880_public_comparison.csv")
    baseline=baseline[baseline.arm.isin(["working parent 2025","CATCH","DADA","LEFT","Level deviation","PCA","TimeRCD","TimeRadar (official pretrained)"])].copy()
    baseline=baseline.rename(columns={"arm":"model"})
    baseline["name"]="archive"
    emit(pd.concat([pub,baseline],ignore_index=True)[["domain","model",*M,"entities","training_seeds","training","availability","AP_sd","ROC_AUC_sd","VUS_PR_sd","VUS_ROC_sd"]],"table1_public")
    q=t.query("panel=='query' and domain!='SMD'").groupby(["domain","name"])[M].mean().reset_index()
    q["post_Z_update_parameters"]=q.name.map({"Z":0,"off":0,"shuffle":0,"U":2096,"S":2096})
    q["training_seeds"]=1;q["entities"]=1
    q["training"]=q.name.map({"Z":"shared normal source correlation; frozen parent","off":"same weight, correlation off",
        "shuffle":"same weight, correspondence shuffle","U":"mixed target NLL + normal source replay","S":"normal source continuation only"})
    old=pd.read_csv(ROOT/"docs/experiments/protected_peer_state/entity.csv").query("variant=='protected_peer' and seed==2025 and panel=='query' and task in ['PSM','SWAT'] and name in ['Z','replay']")
    old["domain"]=old.task;old["post_Z_update_parameters"]=old.name.map({"Z":0,"replay":767})
    old["name"]=old.name.map({"Z":"archived4c Z","replay":"archived4c ordinary U"})
    old["training_seeds"]=1;old["entities"]=1
    old["training"]="archived4c; different update permission/optimizer, not strict parameter ablation"
    emit(pd.concat([q,old],ignore_index=True)[["domain","name",*M,"post_Z_update_parameters","training_seeds","entities","training"]],"table2_query")
    pairrows=[]
    for domain in ("PSM","SWAT"):
        z=q[q.domain==domain].set_index("name")
        for a,b in (("U","Z"),("U","S"),("S","Z"),("Z","off"),("Z","shuffle")):
            pairrows.append(dict(domain=domain,contrast=a+" minus "+b,**{m:z.loc[a,m]-z.loc[b,m] for m in M}))
    emit(pd.DataFrame(pairrows),"query_pairs")
    contrasts=[]
    for panel in ("public","query"):
        u=t[t.panel==panel].pivot(index="task",columns="name",values=M)
        for a,b in (("Z","off"),("Z","shuffle")):
            r=pd.DataFrame({m:u[m][a]-u[m][b] for m in M}).reset_index()
            r["domain"]=r.task.where(~r.task.str.startswith("machine"),"SMD")
            r["contrast"]=a+" minus "+b;r["panel"]=panel;contrasts.append(r)
    pair=pd.concat(contrasts,ignore_index=True)
    emit(pair,"paired_entity")
    emit(pair.groupby(["domain","panel","contrast"])[M].mean().reset_index(),"table3_controls")
    emit(t.query("domain=='SMD'")[["task","panel","name",*M,"start","stop","positives"]],"smd28_entity")
    spread=[]
    for contrast,g in pair.query("domain=='SMD' and panel=='public'").groupby("contrast"):
        for metric in M:
            v=g[metric]
            spread.append(dict(contrast=contrast,metric=metric,devices=len(v),mean=v.mean(),median=v.median(),
                device_sample_sd=v.std(ddof=1),wins=int((v>0).sum()),ties=int((v==0).sum()),losses=int((v<0).sum()),
                top3_positive_share=v.clip(lower=0).nlargest(3).sum()/max(v.clip(lower=0).sum(),1e-30)))
    emit(pd.DataFrame(spread),"smd_spread")
    mech=pd.read_csv(d/"mechanism.csv")
    emit(mech.groupby(["stage","task","control","bank","kind","end"])[["AUC","difference_mean","difference_median"]].mean().reset_index(),"table3_mechanism")
    emit(mech,"mechanism_strata")
    for name in ("normal_moments","normal_repeatability","normal_physical","normal_endpoints","source_curve"):
        emit(pd.read_csv(d/(name+".csv")),name+"_table")
    print("Marginal-preserving model tables rebuilt; all28 SMD devices retained")

def readability_tables():
    d=OUT/"cross_background/readability"
    if not (d/"comparison.csv").exists():
        raise FileNotFoundError("Run frozen readability diagnostic and copy its numerical CSV first")
    def emit(t,name):
        t.to_csv(d/(name+".csv"),index=False)
        shown=t.fillna("NA")
        (d/(name+".md")).write_text(shown.to_markdown(index=False,floatfmt=".6f")+"\n",encoding="utf-8")
        (d/(name+".tex")).write_text(t.to_latex(index=False,float_format="%.6f",escape=True,na_rep="NA"),encoding="utf-8")
    t=pd.read_csv(d/"comparison.csv")
    columns=["source","role","readout","location","n_pairs","unique_backgrounds","AUC",
             "cross_background_AUC","paired_win","paired_tie","difference_mean","difference_median",
             "difference_q05","difference_q95"]
    emit(t[columns],"table_readability")
    emit(pd.read_csv(d/"decomposition.csv"),"table_decomposition")
    emit(pd.read_csv(d/"distributions.csv"),"table_distributions")
    if (d/"optimization_control.csv").exists():
        emit(pd.read_csv(d/"optimization_control.csv"),"table_optimization_control")
    print("Frozen readout comparison and contribution tables rebuilt; no target inference")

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
    dose_tables()
    c880_tables()
    cross_tables()
    print("all30 tasks, single development seed, complete matched tables")


if __name__ == "__main__":
    import sys
    if "--innovation-correlation" in sys.argv:
        correlation_tables()
    elif "--readability" in sys.argv:
        readability_tables()
    else:
        main()
