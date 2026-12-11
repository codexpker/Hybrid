"""Aggregate only complete cohorts from the immutable endpoint metric snapshots."""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]/"docs/experiments/lag_masked/range_restoration"
WORK = BASE/"paper_completion"
METRICS = ["AP","ROC_AUC","VUS_PR","VUS_ROC"]
ARMS = {"A":"MMA","C":"Ours"}
EXTERNAL = {"AnomalyTransformer":("Anomaly Transformer",100,"End of 100-point tile"),
            "GDN":("GDN",15,"Window endpoint; trailing four residuals"),
            "TranAD":("TranAD",10,"Last observed window point")}
F_MODES = ["F","normal_support","scratch_F"]
KEY = ["arm","mode","task","seed","panel","axis"]


def domain(x):
    return x.where(x.isin(["PSM","SWAT"]),"SMD").replace({"SWAT":"SWaT"})


def summarize(data,name,panel,nseeds,nsmd,permission,context,availability):
    rows=[]
    for d,g in data.groupby(domain(data.task)):
        expected=nsmd if d=="SMD" else 1
        per=g.groupby("seed")
        if len(per)!=nseeds or any(len(v)!=expected or v.task.nunique()!=expected for _,v in per):
            continue
        means=per[METRICS].mean()
        rows.append(dict(domain=d,method=name,panel=panel,training_seeds=nseeds,entities=expected,
                         training=permission,context=context,availability=availability,
                         **means.mean().to_dict(), **means.std(ddof=1).add_suffix("_sd").to_dict()))
    return rows


def collect():
    entity=WORK/"entity.csv"
    if not entity.exists():
        return [],[],pd.DataFrame()
    fresh=pd.read_csv(entity,float_precision="round_trip")
    old=pd.concat([pd.read_csv(p,float_precision="round_trip") for p in
                   [BASE/"sealed/entity.csv",BASE/"confirmation/sealed/entity.csv",
                    BASE/"u_repeats/sealed/entity.csv"]],ignore_index=True)
    old=old[old.axis.eq("original") & old.arm.isin(ARMS)].drop_duplicates(KEY)
    first,second=[],[]
    for m,(name,width,avail) in EXTERNAL.items():
        g=fresh[fresh.arm.eq(m)]
        if g.empty:
            continue
        # A method covering only part of the public axis is paired with the
        # recomputed C score from that same intersection on each affected task.
        part=g[g.axis.eq("original")]
        for d,z in g.groupby(domain(g.task)):
            if z.axis.ne("original").any():
                group="Coverage intersection for "+name
                first.extend(summarize(z,name,group,1,28,"Known-normal FIT/SELECT",f"W{width}",avail))
                matched=[]
                for r in z.itertuples():
                    full = old if r.axis=="original" else fresh
                    matched.append(full[(full.task==r.task)&(full.axis==r.axis)&
                                        (full.panel=="public")&(full.arm=="C")&(full["mode"]=="Z")])
                first.extend(summarize(pd.concat(matched),"Ours",group,3,28,"Normal multi-source Z","W192/P16","Window endpoint"))
                part=part[domain(part.task)!=d]
        first.extend(summarize(part,name,"Target-normal training",1,28,"Known-normal FIT/SELECT",
                               f"W{width}",avail))
    base=fresh[fresh.axis.eq("original") & fresh.arm.isin(ARMS)]
    for (arm,mode,axis),g in base[base["mode"].isin(["N","scratch_N"])].groupby(["arm","mode","panel"]):
        name=ARMS[arm]+(" (source init.)" if mode=="N" else " (random init.)")
        dest=first if axis=="public" else second
        dest.extend(summarize(g,name,"Project target-only normal FIT, three seeds",3,28,
                              "Known-normal FIT only, no replay; normal SELECT","W192/P16","Window endpoint"))
    few=pd.concat([old[old["mode"].isin(F_MODES)],base[base["mode"].isin(F_MODES)]])
    few=few[few.panel.eq("query")].drop_duplicates(KEY)
    for (arm,mode),g in few.groupby(["arm","mode"]):
        name=ARMS[arm]+" "+{"normal_support":"normal support","scratch_F":"random-init F","F":"F"}[mode]
        second.extend(summarize(g,name,"Fixed event cohort, three training seeds",3,10,
                                "Fixed normal support and source replay"+("; labeled event" if mode!="normal_support" else ""),
                                "W192/P16","Window endpoint"))
    eligible = set(few[(few.seed==2025) & (few.arm=="C") & (few["mode"]=="F")].task)
    assert len(eligible)==12
    eligible_old=old[(old.panel=="query") & old.task.isin(eligible) & old["mode"].isin(["Z","S","U"])]
    for (arm,mode),g in eligible_old.groupby(["arm","mode"]):
        second.extend(summarize(g,ARMS[arm]+" "+mode,"Fixed event cohort, three training seeds",3,10,
                                "Archived matched "+mode+" permissions","W192/P16","Window endpoint"))
    q=pd.concat([few,old[(old.panel=="query")&(old["mode"]=="Z")]]).set_index(["task","seed","arm","mode"])
    rows=[]
    for task,seed in few[["task","seed"]].drop_duplicates().itertuples(index=False):
        for arm in ARMS:
            for mode,other,ref in [("F",arm,"Z"),("F",arm,"normal_support"),("F",arm,"scratch_F"),
                                   *([("F","A","F")] if arm=="C" else [])]:
                a,b=(task,seed,arm,mode),(task,seed,other,ref)
                if a in q.index and b in q.index:
                    left,right=q.loc[a],q.loc[b]
                    assert (left.start,left.stop)==(right.start,right.stop)
                    rows.append(dict(task=task,seed=seed,contrast=f"{arm}-{mode} minus {other}-{ref}",
                                     start=left.start,stop=left.stop,**(left[METRICS]-right[METRICS]).to_dict()))
    return first,second,pd.DataFrame(rows)


def export():
    _,_,paired=collect()
    paired.to_csv(WORK/"fewshot_pairs.csv",index=False)
    if paired.empty:
        return
    smd=paired[paired.task.str.startswith("machine")].groupby(["contrast","task"])
    device=smd[METRICS].mean()[smd.seed.nunique()==3]
    device.to_csv(WORK/"fewshot_device.csv")
    summary=[]
    for contrast,g in device.groupby(level=0):
        if len(g)!=10:
            continue
        for metric in METRICS:
            diff=g[metric]
            pos=diff[diff>0]
            summary.append(dict(contrast=contrast,metric=metric,devices=10,mean=diff.mean(),
                                median=diff.median(),wins=len(pos),ties=int((diff==0).sum()),
                                losses=int((diff<0).sum()),largest_positive_share=pos.max()/pos.sum() if len(pos) else None))
    if summary:
        pd.DataFrame(summary).to_csv(WORK/"fewshot_concentration.csv",index=False)


if __name__=="__main__":
    export()
