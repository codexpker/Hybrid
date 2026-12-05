"""Build paper tables/plots from public CSVs only; never read weights or labels."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
M=["AP","ROC_AUC","VUS_PR","VUS_ROC"]
def build(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    def emit(t,name):
        t.to_csv(root/(name+".csv"),index=False)
        text=t.copy()
        if "domain" in text:text["domain"]=text.domain.replace({"SWAT":"SWaT"})
        for m in M:
            if m in text and m+"_sd" in text:
                text[m]=[f"{a:.6f} ± {b:.6f}" if pd.notna(b) else f"{a:.6f} ± NA" for a,b in zip(text[m],text[m+"_sd"])]
        text=text.drop(columns=[m+"_sd" for m in M if m+"_sd" in text])
        (root/(name+".md")).write_text(text.fillna("NA").to_markdown(index=False,floatfmt=".6f")+"\n",encoding="utf-8")
        (root/(name+".tex")).write_text(text.to_latex(index=False,escape=True,na_rep="NA",float_format="%.6f"),encoding="utf-8")
    if (root/"scope.csv").exists():emit(pd.read_csv(root/"scope.csv"),"execution_scope")
    if not (root/"entity.csv").exists():return
    e=pd.read_csv(root/"entity.csv");e["domain"]=e.task.where(~e.task.str.startswith("machine-"),"SMD")
    assert not e.duplicated(["seed","arm","stage","task","name","panel"]).any()
    eligible=None
    if (root/"qualification.csv").exists():
        q=pd.read_csv(root/"qualification.csv");eligible=set(q.loc[q.eligible,"task"])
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
    sm=pd.DataFrame(summary);emit(sm,"summary")
    emit(sm[(sm.panel=="public") & (sm.cohort=="all_available") & sm.arm.isin(["base","full"]) & sm.stage.isin(["Z","N","scratch_N"])],"table1_public")
    emit(sm[(sm.panel=="query") & sm.arm.isin(["base","full"])],"table2_target")
    emit(sm[(sm.panel=="public") & (sm.cohort=="all_available") & sm.stage.str.startswith("Z")],"table3_structure")
    pairs=[]
    comparisons=[("full","U","full","Z"),("full","U","full","S"),("full","U","base","U"),
                 ("base","U","base","Z"),("base","U","base","S"),
                 ("full","F","full","normal_support"),("full","F","full","scratch_F"),
                 ("base","F","base","normal_support"),("base","F","base","scratch_F"),
                 ("full","Z","base","Z"),("alpha0","Z","full","Z"),("alpha1","Z","full","Z"),
                 ("self","Z","full","Z"),("lag0","Z","full","Z"),
                 ("full","Z_alpha_override","full","Z"),("full","Z_break_kv","full","Z")]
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
        emit(pd.DataFrame(rows),"paired_macro")
        emit(pp[pp.domain.eq("SMD")],"smd_device_pairs")
    emit(e[e.domain.eq("SMD")],"smd_device_absolute")
    if (root/"references.csv").exists():
        r=pd.read_csv(root/"references.csv");r["domain"]=r.task.where(~r.task.str.startswith("machine-"),"SMD")
        emit(r,"archived_references")
        # Explicitly keep references separate unless their own full device denominator is present.
        rows=[]
        for (d,a),g in r[r.panel.eq("public")].groupby(["domain","arm"]):
            nn=28 if d=="SMD" else 1
            if g.task.nunique()!=nn:continue
            rows.append(dict(domain=d,arm=a,entities=nn,**{m:g[m].mean() for m in M},
                             training=g.training.iloc[0],availability=g.availability.iloc[0]))
        emit(pd.DataFrame(rows),"strong_references")
    if (root/"mechanism.csv").exists():
        emit(pd.read_csv(root/"mechanism.csv"),"table3_mechanism")
    # No partial-model plot is described as a scientific effect.
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if (root/"source_curves.csv").exists():
        c=pd.read_csv(root/"source_curves.csv")
        fig,ax=plt.subplots(figsize=(7,4))
        for (sd,a,st),g in c.groupby(["seed","arm","stage"]):
            ax.plot(g.step,g["select"],label=f"{a}/{sd}/{st}",alpha=.8)
        ax.set(xlabel="Source update",ylabel="Normal SOURCE SELECT objective")
        ax.legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(root/"source_learning.png",dpi=180);plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]/"docs/experiments/lag_masked")
    build(p.parse_args().root)
