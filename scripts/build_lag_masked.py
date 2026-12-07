"""Build paper tables/plots from public CSVs only; never read weights or labels."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
M=["AP","ROC_AUC","VUS_PR","VUS_ROC"]

def read_csv(path):
    # Hashes are opaque identities, even if their prefix looks like scientific notation.
    # Explicit types also preserve leading zeros and bypass unsafe numeric inference.
    ids=("bank","parent","plan","input","checkpoint","code","numeric",
         "bank_sha256","parent_sha256","selected_sha","selected_sha256","checkpoint_sha256")
    return pd.read_csv(path,dtype={key:str for key in ids})

def source_plot(root):
    # No partial-model plot is described as a scientific effect.
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if (root/"source_curves.csv").exists():
        c=read_csv(root/"source_curves.csv")
        fig,axes=plt.subplots(2,1,figsize=(8,7))
        for ax,stage in zip(axes,["warm","source"]):
            for (sd,a),g in c[c.stage.eq(stage)].groupby(["seed","arm"]):
                ax.plot(g.step,g["select"],label=f"{a}, seed{sd}",alpha=.85)
            ax.set(xlabel="Updates within this phase",ylabel="Normal SOURCE SELECT objective",
                   title="Initial shared MMA learning" if stage=="warm" else "Matched extensions from each selected base")
            ax.legend(fontsize=7,ncol=2)
        fig.tight_layout();fig.savefig(root/"source_learning.png",dpi=180);plt.close(fig)

def result_plots(root):
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if (root/"paired_entity.csv").exists():
        p=read_csv(root/"paired_entity.csv")
        u=p[p.contrast.eq("full/Z - base/Z") & p.task.str.startswith("machine-")]
        fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True)
        devices=sorted(u.task.unique())
        for ax,panel in zip(axes,["public","query"]):
            frame=u[u.panel.eq(panel)]
            complete=frame.groupby("seed").task.nunique()
            complete=complete[complete.eq(28)].index
            g=frame[frame.seed.isin(complete)].groupby("task").AP.mean().reindex(devices)*100
            ax.bar(range(len(g)),g,color=["#168078" if v>=0 else "#bc6548" for v in g])
            ax.axhline(0,color="black",lw=.7)
            ax.set(ylabel="AP difference (pp)",title=panel.upper()+f"; candidate minus baseline; n={len(complete)} complete paired seed(s)")
        axes[-1].set_xticks(range(len(devices)),[x.replace("machine-","") for x in devices],rotation=90)
        axes[-1].set_xlabel("SMD device; every available device retained")
        fig.tight_layout();fig.savefig(root/"smd_public_query.png",dpi=180);plt.close(fig)
    if (root/"paired_seed_summary.csv").exists():
        t=read_csv(root/"paired_seed_summary.csv")
        t=t[t.panel.eq("query")]
        fig,axes=plt.subplots(1,2,figsize=(12,4.3))
        panels=[(["full/U - full/Z","full/U - full/S","full/U - base/U"],
                 ["U minus own Z","U minus own S","Candidate U minus baseline U"],"Mixed U; SMD28"),
                (["full/F - full/normal_support","full/F - full/scratch_F"],
                 ["Event F minus normal support","Source-init F minus random-init F"],"Event / initialization; SMD10")]
        for ax,(contrasts,labels,title) in zip(axes,panels):
            for i,(contrast,label) in enumerate(zip(contrasts,labels)):
                g=t[t.contrast.eq(contrast)].set_index("domain").reindex(["PSM","SWAT","SMD"])
                width=.23
                ax.bar(np.arange(3)+(i-(len(contrasts)-1)/2)*width,g.AP*100,width,
                       yerr=g.AP_sd*100,label=label,capsize=3)
            ax.axhline(0,color="black",lw=.7)
            ax.set(xticks=np.arange(3),xticklabels=["PSM","SWaT","SMD"],
                   ylabel="Paired AP difference (pp)",title=title)
            ax.legend(fontsize=7.5)
        fig.suptitle("Matched training-seed means and sample SD; other metrics retained in tables",fontsize=11)
        fig.tight_layout();fig.savefig(root/"adaptation_pairs.png",dpi=180);plt.close(fig)
    if (root/"mechanism.csv").exists():
        t=read_csv(root/"mechanism.csv")
        if "family" not in t:t["family"]=np.where(t.noise.eq(.1),"platform","response")
        u=t[t.seed.eq(2025)&t.stage.eq("Z")&t.unit.eq("system")]
        arms=["base","full","alpha0","alpha1","self","lag0"]
        for bank,g in u.groupby("bank"):
            x=g.pivot_table(index=["family","comparison","lag","noise"],columns="arm",values="AUC").reindex(columns=arms)
            fig,ax=plt.subplots(figsize=(8,max(4,.29*len(x))))
            im=ax.imshow(x.to_numpy(),vmin=0,vmax=1,cmap="viridis",aspect="auto")
            for row in range(len(x)):
                for col in range(len(arms)):
                    value=x.iloc[row,col]
                    if pd.notna(value):
                        ax.text(col,row,f"{value:.3f}",ha="center",va="center",fontsize=7,
                                color="white" if value<.55 else "black")
            ax.set_xticks(range(len(arms)),arms,rotation=25,ha="right")
            ax.set_yticks(range(len(x)),[f"{f}: {a} / lag{b} / noise{c}" for f,a,b,c in x.index],fontsize=8)
            ax.set_title("System AUC, seed2025: "+bank,fontsize=10)
            fig.colorbar(im,ax=ax,label="AUC (not false-positive rate)")
            fig.tight_layout();fig.savefig(root/("mechanism_"+bank+".png"),dpi=180);plt.close(fig)

def build(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    def emit(t,name,columns=None):
        t.to_csv(root/(name+".csv"),index=False)
        text=t.copy()
        if "domain" in text:text["domain"]=text.domain.replace({"SWAT":"SWaT"})
        for m in M:
            if m in text and m+"_sd" in text:
                text[m]=["NA" if pd.isna(a) else f"{a:.6f} \u00b1 {b:.6f}" if pd.notna(b) else f"{a:.6f} \u00b1 NA" for a,b in zip(text[m],text[m+"_sd"])]
        text=text.drop(columns=[m+"_sd" for m in M if m+"_sd" in text])
        if columns is not None:
            text=text[[k for k in columns if k in text]]
            if "cohort" in text:text["cohort"]=text.cohort.replace({"all_available":"All targets","F_eligible":"F-qualified"})
            text=text.rename(columns={"domain":"Dataset","model":"Method","mode":"Setting","cohort":"Cohort",
                                      "ROC_AUC":"ROC-AUC","VUS_PR":"VUS-PR","VUS_ROC":"VUS-ROC"})
        caption=""
        if name in ("table1_public","table2_target","table3_structure","table3_mechanism_summary"):
            pending=(root/"scope.csv").exists() and read_csv(root/"scope.csv").status.ne("completed").any()
            caption=("In-progress development snapshot. " if pending else "Frozen computed results. ")
            caption+=("Metrics use raw [0,1] units. Sample SD is across available complete training-seed results, not devices; one seed has NA SD. "
                      "Exact seeds, permissions and device denominators remain in the CSV and companion statistics table. "
                      "Use explicitly matched pair tables for differences.\n\n")
            if name=="table3_structure":caption+="All structural/readout rows use seed2025 only, matching the trained ablations.\n\n"
        (root/(name+".md")).write_text(caption+text.fillna("NA").to_markdown(index=False,floatfmt=".6f")+"\n",encoding="utf-8")
        latex=text.to_latex(index=False,escape=True,na_rep="NA",float_format="%.6f")
        if caption:latex="% "+caption.replace("\n"," ").strip()+"\n"+latex
        latex=latex.replace("\u00b1",r"\(\pm\)")
        (root/(name+".tex")).write_text(latex,encoding="utf-8")
    if (root/"scope.csv").exists():emit(read_csv(root/"scope.csv"),"execution_scope")
    if (root/"endpoint_progress.csv").exists():emit(read_csv(root/"endpoint_progress.csv"),"endpoint_progress")
    if (root/"archived_rank_panel64.csv").exists():
        emit(read_csv(root/"archived_rank_panel64.csv"),"archived_rank_panel64")
    source_plot(root)
    if not (root/"entity.csv").exists():return
    e=read_csv(root/"entity.csv");e["domain"]=e.task.where(~e.task.str.startswith("machine-"),"SMD")
    assert not e.duplicated(["seed","arm","stage","task","name","panel"]).any()
    eligible=None
    if (root/"qualification.csv").exists():
        q=read_csv(root/"qualification.csv");eligible=set(q.loc[q.eligible,"task"])
    else:
        eligible=set(e.loc[e.stage.eq("F"),"task"])
    seed=[]
    for cohort,u in [("all_available",e),("F_eligible",e[e.task.isin(eligible)])]:
        keys=["domain","arm","stage","name","panel","seed"]
        for v,g in u.groupby(keys):
            domain,arm,stage,name,panel,sd=v
            expected=10 if cohort=="F_eligible" and domain=="SMD" else 28 if domain=="SMD" else 1
            seed.append(dict(zip(keys,v),**{m:float(g[m].mean()) if g.task.nunique()==expected else np.nan for m in M},
                entities=g.task.nunique(),expected_entities=expected,cohort=cohort,
                complete=g.task.nunique()==expected))
    macro=pd.DataFrame(seed);emit(macro,"seed_macro")
    summary=[]
    keys=["domain","arm","stage","name","panel","cohort","expected_entities"]
    for vals,u in macro.groupby(keys):
        good=u[u.complete]
        row=dict(zip(keys,vals),entities=vals[-1] if len(good) else 0,
                 training_seeds=len(good),complete_seeds=",".join(map(str,sorted(good.seed))))
        for m in M:row[m]=good[m].mean();row[m+"_sd"]=good[m].std(ddof=1)
        row["training"]=("normal target FIT + source replay" if vals[2] in ("N","scratch_N")
              else "mixed target + normal source replay" if vals[2]=="U"
              else "normal source continuation" if vals[2]=="S"
              else "normal support + event + source replay" if vals[2] in ("F","scratch_F")
              else "normal support + source replay" if vals[2]=="normal_support" else "normal TEP+HAI")
        summary.append(row)
    sm=pd.DataFrame(summary)
    titles={"base":"MMA shared baseline (project protocol)","full":"Lag-aligned fractional masked",
            "alpha0":"Fixed time coordinate","alpha1":"Fixed Fourier coordinate",
            "self":"Self-variable read","lag0":"Zero-lag read"}
    sm["model"]=sm.arm.map(titles)
    sm["mode"]=sm.stage.map({"Z":"Z","U":"U: ordinary replay","S":"S: source continuation",
        "N":"N: source initialization","scratch_N":"N: random initialization",
        "normal_support":"Normal support","F":"Event F","scratch_F":"Random-initialization F",
        "Z_alpha_override":"Source-mean alpha intervention","Z_break_kv":"K/V correspondence intervention"})
    emit(sm,"summary")
    emit(sm[(sm.panel=="public") & (sm.cohort=="all_available") & sm.arm.isin(["base","full"]) & sm.stage.isin(["Z","N","scratch_N"])],"table1_public",["domain","model","mode",*M])
    target_rows=sm[(sm.panel=="query") & sm.arm.isin(["base","full"]) &
        ((sm.cohort.eq("all_available") & sm.stage.isin(["Z","U","S","N","scratch_N"])) |
         (sm.cohort.eq("F_eligible") & sm.stage.isin(["Z","U","normal_support","F","scratch_F"])))]
    emit(target_rows,"table2_target",["domain","model","mode","cohort",*M])
    structure=macro[(macro.panel=="public") & macro.cohort.eq("all_available") &
                    macro.stage.str.startswith("Z") & macro.seed.eq(2025)].copy()
    structure["model"]=structure.arm.map(titles)
    structure["mode"]=structure.stage.map(dict(zip(sm.stage,sm["mode"])))
    structure["training_seeds"]=structure.complete.astype(int)
    structure["complete_seeds"]=np.where(structure.complete,"2025","")
    for m in M:structure[m+"_sd"]=np.nan
    emit(structure,"table3_structure",["domain","model","mode",*M])
    emit(sm[["domain","model","mode","panel","cohort","entities","expected_entities","training_seeds","complete_seeds","training"]],"table_statistics_notes")
    pairs=[]
    comparisons=[("full","U","full","Z"),("full","U","full","S"),("full","U","base","U"),
                 ("base","U","base","Z"),("base","U","base","S"),
                 ("full","F","full","normal_support"),("full","F","full","scratch_F"),
                 ("base","F","base","normal_support"),("base","F","base","scratch_F"),
                 ("full","F","full","Z"),("full","normal_support","full","Z"),
                 ("base","F","base","Z"),("base","normal_support","base","Z"),
                 ("full","Z","base","Z"),("alpha0","Z","full","Z"),("alpha1","Z","full","Z"),
                 ("self","Z","full","Z"),("lag0","Z","full","Z"),
                 ("full","Z_alpha_override","full","Z"),("full","Z_break_kv","full","Z"),
                 # Descriptive permission contrasts, never a way to select U from N.
                 ("full","N","full","Z"),("full","N","full","U"),
                 ("full","N","full","scratch_N"),("base","N","base","Z"),
                 ("base","N","base","U"),("base","N","base","scratch_N"),
                 ("full","N","base","N")]
    for la,ls,ra,rs in comparisons:
        a=e[(e.arm==la)&(e.stage==ls)].set_index(["task","seed","panel","start","stop"])
        b=e[(e.arm==ra)&(e.stage==rs)].set_index(["task","seed","panel","start","stop"])
        ix=a.index.intersection(b.index)
        if not len(ix):continue
        u=(a.loc[ix,M]-b.loc[ix,M]).reset_index()
        u["contrast"]=f"{la}/{ls} - {ra}/{rs}";pairs.append(u)
    if pairs:
        pp=pd.concat(pairs,ignore_index=True);pp["domain"]=pp.task.where(~pp.task.str.startswith("machine-"),"SMD")
        emit(pp,"paired_entity")
        rows=[]
        for vals,g in pp.groupby(["contrast","domain","panel","seed"]):
            row=dict(zip(["contrast","domain","panel","seed"],vals),entities=g.task.nunique(),
                     **{m:g[m].mean() for m in M},AP_device_median=g.AP.median(),
                     AP_win=int((g.AP>1e-12).sum()),AP_tie=int((g.AP.abs()<=1e-12).sum()),
                     AP_loss=int((g.AP< -1e-12).sum()))
            gains=g.AP.clip(lower=0).sort_values(ascending=False)
            row["positive_gain_top3_share"]=gains.head(3).sum()/gains.sum() if gains.sum()>0 else np.nan
            rows.append(row)
        paired=pd.DataFrame(rows)
        paired["expected_entities"]=[10 if d=="SMD" and ("F" in c or "normal_support" in c)
                                     else 28 if d=="SMD" else 1
                                     for d,c in zip(paired.domain,paired.contrast)]
        paired["complete"]=paired.entities.eq(paired.expected_entities)
        paired.loc[~paired.complete,M]=np.nan
        emit(paired,"paired_macro")
        summary=[]
        for vals,g in paired.groupby(["contrast","domain","panel","expected_entities"]):
            good=g[g.complete]
            row=dict(zip(["contrast","domain","panel","expected_entities"],vals),
                     training_seeds=len(good),entities=vals[-1] if len(good) else 0)
            for m in M:row[m]=good[m].mean();row[m+"_sd"]=good[m].std(ddof=1)
            summary.append(row)
        emit(pd.DataFrame(summary),"paired_seed_summary")
        emit(pp[pp.domain.eq("SMD")],"smd_device_pairs")
        good=paired[paired.domain.eq("SMD") & paired.complete][["contrast","panel","seed"]]
        smd=pp[pp.domain.eq("SMD")].merge(good,on=["contrast","panel","seed"],validate="many_to_one")
        devices=[]
        for vals,g in smd.groupby(["contrast","panel","task"]):
            row=dict(zip(["contrast","panel","task"],vals),training_seeds=g.seed.nunique(),
                     complete_seeds=",".join(map(str,sorted(g.seed.unique()))),
                     AP_positive_seeds=int(g.AP.gt(1e-12).sum()))
            for m in M:row[m]=g[m].mean();row[m+"_sd"]=g[m].std(ddof=1)
            devices.append(row)
        if devices:
            dev=pd.DataFrame(devices);emit(dev,"smd_device_seed_mean")
            distribution=[]
            for vals,g in dev.groupby(["contrast","panel"]):
                assert g.training_seeds.nunique()==1
                gains=g.set_index("task").AP.clip(lower=0).sort_values(ascending=False)
                losses=(-g.set_index("task").AP).clip(lower=0).sort_values(ascending=False)
                row=dict(zip(["contrast","panel"],vals),entities=len(g),
                    training_seeds=int(g.training_seeds.iloc[0]),AP_device_median=g.AP.median(),
                    AP_device_sd=g.AP.std(ddof=1),AP_win=int(g.AP.gt(1e-12).sum()),
                    AP_tie=int(g.AP.abs().le(1e-12).sum()),AP_loss=int(g.AP.lt(-1e-12).sum()),
                    positive_gain_top3_share=gains.head(3).sum()/gains.sum() if gains.sum()>0 else np.nan,
                    positive_gain_top3_devices=",".join(gains[gains.gt(0)].head(3).index),
                    negative_loss_top3_share=losses.head(3).sum()/losses.sum() if losses.sum()>0 else np.nan,
                    negative_loss_top3_devices=",".join(losses[losses.gt(0)].head(3).index))
                for m in M:row[m]=g[m].mean()
                distribution.append(row)
            emit(pd.DataFrame(distribution),"smd_gain_distribution")
    emit(e[e.domain.eq("SMD")],"smd_device_absolute")
    if (root/"qualification.csv").exists():
        q=read_csv(root/"qualification.csv")
        frows=[]
        for task,legal in zip(q.task,q.eligible):
            for seed in (2025,2026,2027):
                for arm in ("base","full"):
                    for stage in ("F","normal_support","scratch_F"):
                        hit=e[e.task.eq(task)&e.seed.eq(seed)&e.arm.eq(arm)&e.stage.eq(stage)&e.panel.eq("query")]
                        row=dict(task=task,seed=seed,arm=arm,stage=stage,eligible=bool(legal),
                                 status="sealed" if len(hit) else "pending" if legal else "NA: original support qualification insufficient")
                        row.update({m:hit[m].iloc[0] if len(hit) else np.nan for m in M})
                        frows.append(row)
        emit(pd.DataFrame(frows),"F_qualification_and_results")
    if (root/"references.csv").exists():
        r=read_csv(root/"references.csv");r["domain"]=r.task.where(~r.task.str.startswith("machine-"),"SMD")
        emit(r,"archived_references")
        # Explicitly keep references separate unless their own full device denominator is present.
        rows=[]
        for (d,a),g in r[r.panel.eq("public")].groupby(["domain","arm"]):
            nn=28 if d=="SMD" else 1
            if g.task.nunique()!=nn:continue
            rows.append(dict(domain=d,arm=a,entities=nn,**{m:g[m].mean() for m in M},
                             training=g.training.iloc[0],availability=g.availability.iloc[0]))
        emit(pd.DataFrame(rows),"strong_references")
        # Aggregate devices BEFORE archived model repeats, retaining true repeat semantics.
        r["ref_model"]=r.arm.str.replace(r"CATCH_\d+$","CATCH",regex=True)
        r["repeat"]=r.seed.fillna(0) if "seed" in r else 0
        catch=r.arm.str.startswith("CATCH_")
        r.loc[catch,"repeat"]=r.loc[catch,"arm"].str.rsplit("_",n=1).str[-1].astype(int)
        pubrows=[]
        for (domain,model),g in r[r.panel.eq("public")].groupby(["domain","ref_model"]):
            expected=28 if domain=="SMD" else 1
            byseed=[]
            for repeat,z in g.groupby("repeat"):
                if z.task.nunique()==expected:byseed.append(z[M].mean())
            values=pd.DataFrame(byseed,columns=M)
            row=dict(domain=domain,arm=model,model={"official":"TimeRadar (official pretrained)"}.get(model,model),
                     stage="Z",mode="Archived reference",entities=expected if len(values) else 0,
                     expected_entities=expected,training_seeds=len(values),
                     training=g.training.iloc[0],availability=g.availability.iloc[0])
            for m in M:row[m]=values[m].mean();row[m+"_sd"]=values[m].std(ddof=1)
            pubrows.append(row)
        refs=pd.DataFrame(pubrows);emit(refs,"reference_summary")
        new=sm[(sm.panel=="public") & sm.cohort.eq("all_available") & sm.arm.isin(["base","full"]) & sm.stage.isin(["Z","N","scratch_N"])].copy()
        new["availability"]="Causal at W192 endpoint"
        combined=pd.concat([new,refs],ignore_index=True,sort=False)
        def permission(row):
            if row["stage"] in ("N","scratch_N"):return "Target normal + source replay"
            if row["arm"] in ("base","full","4c working reference"):return "Normal source + target scaler"
            if row["arm"] in ("official","DADA","TimeRCD"):return "Official pretrained + target scaler"
            if row["arm"]=="Level deviation":return "Target normal statistics"
            return "Target normal training"
        combined["permission"]=combined.apply(permission,axis=1)
        emit(combined,"table1_public",["domain","model","mode","permission",*M])
        emit(combined[["domain","model","mode","entities","expected_entities","training_seeds","training","availability"]],
             "table1_permissions_and_statistics")
    if (root/"normal_diagnostic_entity.csv").exists():
        n=read_csv(root/"normal_diagnostic_entity.csv")
        n["domain"]=n.task.where(~n.task.str.startswith("machine-"),"SMD")
        rows=[]
        for vals,g in n.groupby(["domain","arm","mode","role","seed"]):
            expected=28 if vals[0]=="SMD" else 1
            rows.append(dict(zip(["domain","arm","mode","role","seed"],vals),entities=g.task.nunique(),
                expected_entities=expected,complete=g.task.nunique()==expected,
                mse=g.mse.mean() if g.task.nunique()==expected else np.nan,
                loss=g.loss.mean() if g.task.nunique()==expected else np.nan))
        ns=pd.DataFrame(rows);emit(ns,"normal_diagnostic_seed_macro")
        rows=[]
        for vals,g in ns.groupby(["domain","arm","mode","role"]):
            good=g[g.complete]
            rows.append(dict(zip(["domain","arm","mode","role"],vals),training_seeds=len(good),
                mse=good.mse.mean(),mse_seed_sd=good.mse.std(ddof=1),
                loss=good.loss.mean(),loss_seed_sd=good.loss.std(ddof=1)))
        emit(pd.DataFrame(rows),"normal_diagnostic_summary")
    if (root/"mechanism.csv").exists():
        mech=read_csv(root/"mechanism.csv")
        emit(mech,"table3_mechanism")  # Full lag/noise strata remain available.
        if "family" not in mech:mech["family"]=np.where(mech.noise.eq(.1),"platform","response")
        keys=["bank","arm","stage","family","unit","comparison"]
        per_seed=mech.groupby(keys+["seed"],dropna=False).agg(
            AUC=("AUC","mean"),conditions=("AUC","size")).reset_index()
        rows=[]
        for vals,g in per_seed.groupby(keys,dropna=False):
            row=dict(zip(keys,vals),AUC=g.AUC.mean(),AUC_seed_sd=g.AUC.std(ddof=1),
                     training_seeds=g.seed.nunique(),conditions_per_seed=int(g.conditions.iloc[0]))
            assert g.conditions.nunique()==1
            rows.append(row)
        emit(pd.DataFrame(rows),"table3_mechanism_summary")
        ixkeys=["bank","family","lag","noise","comparison","unit","seed","endpoint"]
        contrasts=[("full","Z","base","Z")]
        contrasts += [(a,"Z","full","Z") for a in ("alpha0","alpha1","self","lag0")]
        contrasts += [("full",stage,"full","Z") for stage in ("Z_alpha_override","Z_break_kv")]
        for a in ("base","full"):
            contrasts += [(a,"S",a,"Z")]
            for task in ("PSM","SWAT"):
                contrasts += [(a,"U_"+task,a,"Z"),(a,"U_"+task,a,"S"),
                              (a,"F_"+task,a,"normal_support_"+task),
                              (a,"F_"+task,a,"scratch_F_"+task)]
        effects=[]
        for la,ls,ra,rs in contrasts:
            left=mech[mech.arm.eq(la)&mech.stage.eq(ls)].set_index(ixkeys)
            right=mech[mech.arm.eq(ra)&mech.stage.eq(rs)].set_index(ixkeys)
            ix=left.index.intersection(right.index)
            if not len(ix):continue
            u=(left.loc[ix,["AUC","paired_mean","win"]]-right.loc[ix,["AUC","paired_mean","win"]]).reset_index()
            u["contrast"]=f"{la}/{ls} - {ra}/{rs}";effects.append(u)
        if effects:emit(pd.concat(effects,ignore_index=True),"mechanism_paired_effects")
    result_plots(root)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]/"docs/experiments/lag_masked")
    build(p.parse_args().root)
