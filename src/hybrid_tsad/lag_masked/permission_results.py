"""Post-seal metrics for one registered permission contrast, not model selection."""
import json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .engine import run_root,model_path
from .data import ROOT,Target,write,digest
from .attribution_analysis import events

R=run_root("freeze_read")
METRICS=["AP","ROC_AUC","VUS_PR","VUS_ROC"]

def table(root,name,rows):
    t=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    t.to_csv(root/(name+".csv"),index=False)
    show=t.copy()
    if "task" in show:show["task"]=show.task.replace({"SWAT":"SWaT"})
    show=show.rename(columns={"ROC_AUC":"ROC-AUC","VUS_PR":"VUS-PR","VUS_ROC":"VUS-ROC"})
    (root/(name+".md")).write_text(show.to_markdown(index=False,floatfmt=".6f")+"\n",encoding="utf-8")
    (root/(name+".tex")).write_text(show.to_latex(index=False,float_format=lambda x:f"{x:.6f}"),encoding="utf-8")
    return t

def collect():
    start=time.perf_counter();pub=R/"published";pub.mkdir(parents=True,exist_ok=True)
    required=[R/"banks/2025/full"/t/m/"receipt.json" for t in ("PSM","SWAT") for m in ("N","U","S")]
    assert all(p.exists() for p in required),"All six score banks must be sealed before evaluation"
    assert all((R/"mechanisms/2025/full"/(m+("_"+t if t else ""))/"receipt.json").exists()
               for m,t in (("N","PSM"),("U","PSM"),("N","SWAT"),("U","SWAT"),("S",None)))
    from ..native_fraction.revision_metrics import measure
    from ..native_fraction.measure import labels
    with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(measure,required))
    entity=[];identities=[];panels=[];witnesses=[];curves=[];normal=[]
    for p in sorted((R/"models/2025/full").glob("*/done.json")):
        done=json.loads(p.read_text());old=model_path(2025,"full",done["mode"],done["task"])
        olddone=json.loads((old/"done.json").read_text())
        assert done["reference_z"]==olddone["reference_z"] and done["plan"]==olddone["plan"]
        witness=json.loads((p.parent/"permission_final.json").read_text())
        assert witness["read_before"]==witness["read_after"] and witness["zero_step_all_state_equal"]
        witnesses.append(dict(endpoint=p.parent.name,**witness))
        published_done=dict(done)
        published_done["legacy_target_labels_read_field"]=published_done.pop("target_labels_read")
        published_done.update(query_labels_used_for_training=False,normal_target_training_labels_used=done["mode"]=="N")
        identities.append(dict(endpoint=p.parent.name,**published_done,permission_final=digest(p.parent/"permission_final.json")))
        for line in (p.parent/"curve.jsonl").read_text().splitlines():curves.append(dict(endpoint=p.parent.name,**json.loads(line)))
        if (p.parent/"normal_diagnostic.json").exists():
            a=pd.DataFrame(json.loads((p.parent/"normal_diagnostic.json").read_text()))
            for role,g in a.groupby("role"):
                normal.append(dict(endpoint=p.parent.name,role=role,count=int(g["count"].sum()),
                    mse=float(np.average(g.mse,weights=g["count"])),loss=float(np.average(g.loss,weights=g["count"]))))
        z=dict(np.load(p.parent/"fixed_panel_0.npz"))
        for step in (1,1000,2000):
            a=dict(np.load(p.parent/f"fixed_panel_{step}.npz"))
            for key,v in a.items():
                difference=v-z[key]
                panels.append(dict(endpoint=p.parent.name,step=step,quantity=key,count=v.size,
                    mean=float(v.mean()),RMS=float(np.sqrt(np.mean(v*v))),
                    change_mean=float(difference.mean()),change_RMS=float(np.sqrt(np.mean(difference*difference)))))
    assert len(witnesses)==5
    for task in ("PSM","SWAT"):
        for arm in ("base","full"):
            for stage in ("Z","N","U","S"):
                p=ROOT/"banks/2025"/arm/task/stage
                t=pd.read_csv(p/"metrics.csv",dtype={"bank":str,"parent":str})
                t["model"]=arm+"_"+stage;t["permission"]="archived_all_parameters"
                entity.append(t)
        for stage in ("N","U","S"):
            p=R/"banks/2025/full"/task/stage
            t=pd.read_csv(p/"metrics.csv",dtype={"bank":str,"parent":str})
            t["model"]="freeze_read_"+stage;t["permission"]="encoder_head_only; read backward live"
            entity.append(t)
    e=pd.concat(entity,ignore_index=True);table(pub,"entity",e)
    table(pub,"query_absolute",e[e.panel.eq("query")][["task","model","permission","start","stop","positives"]+METRICS])
    table(pub,"public_normal",e[e.panel.eq("public")][["task","model","permission","start","stop","positives"]+METRICS])
    contrasts=[("freeze_read_N",x) for x in ("full_N","base_N","full_Z")]+[("freeze_read_U",x) for x in ("full_U","base_U","full_Z","freeze_read_S")]
    pairs=[];distribution=[];erows=[];effects=[]
    for task in ("PSM","SWAT"):
        q=e[e.task.eq(task)&e.panel.eq("query")].set_index("model")
        for left,right in contrasts:
            assert tuple(q.loc[left,["start","stop","positives"]])==tuple(q.loc[right,["start","stop","positives"]])
            pairs.append(dict(task=task,contrast=left+" - "+right,count=int(q.loc[left,"stop"]-q.loc[left,"start"]),
                **{m:float(q.loc[left,m]-q.loc[right,m]) for m in METRICS}))
        t=Target(task);lo,hi=t.panels["query"];ends=np.arange(lo,hi);all_y=labels(task)
        y=all_y[lo:hi]>0;cum=np.r_[0,np.cumsum(all_y>0)];clean=cum[ends+1]-cum[ends-191]==0
        groups=dict(event_endpoint=y,full_192_normal=clean,normal_endpoint_event_overlap=(~y)&(~clean))
        vectors={};ranks={}
        for model in q.index:
            frozen=model.startswith("freeze_read_");stage=model.rsplit("_",1)[1];arm="base" if model.startswith("base_") else "full"
            path=(R if frozen else ROOT)/"banks/2025"/arm/task/stage
            receipt=json.loads((path/"receipt.json").read_text())
            assert digest(path/"scores.npz")==receipt["bank"]
            assert receipt["input"]["panels"]["query"]==[lo,hi] and receipt["input"]["numeric"]==t.identity["numeric"]
            with np.load(path/"scores.npz") as bank:s=bank[stage+"_query"]
            vectors[model]=s;ranks[model]=rankdata(s)/len(s)
            for group,at in groups.items():
                if not at.any():continue
                v=s[at];quant=np.quantile(v,[.5,.95,.99,.999])
                distribution.append(dict(task=task,model=model,group=group,count=int(at.sum()),mean=float(v.mean()),
                    median=quant[0],q95=quant[1],q99=quant[2],q999=quant[3],rank_mean=float(ranks[model][at].mean())))
            for event,(a,b) in enumerate(events(all_y)):
                at=(ends>=a)&(ends<b)
                if at.any():erows.append(dict(task=task,model=model,event=event,start=int(a),stop=int(b),
                    query_points=int(at.sum()),score_mean=float(s[at].mean()),score_median=float(np.median(s[at])),rank_mean=float(ranks[model][at].mean())))
        for left,right in contrasts:
            dr=ranks[left]-ranks[right];ds=vectors[left]-vectors[right]
            for group,at in groups.items():
                if at.any():effects.append(dict(task=task,contrast=left+" - "+right,group=group,count=int(at.sum()),
                    score_change_mean=float(ds[at].mean()),rank_change_mean=float(dr[at].mean()),rank_decrease_fraction=float((dr[at]<0).mean())))
    table(pub,"paired_query",pairs);table(pub,"query_distributions",distribution)
    table(pub,"events",erows);table(pub,"rank_effects",effects)
    table(pub,"fixed_panel_changes",panels);table(pub,"curves",curves);table(pub,"normal_diagnostic",normal)
    mechanisms=[]
    for root,prefix in ((ROOT,"all"),(R,"freeze_read")):
        for p in (root/"mechanisms/2025").glob("*/*/metrics.csv"):
            if p.parents[1].name not in ("base","full"):continue
            if p.parent.name not in ("Z","U_PSM","U_SWAT","S","N_PSM","N_SWAT"):continue
            a=pd.read_csv(p);a["model"]=prefix+"_"+p.parents[1].name+"_"+p.parent.name
            mechanisms.append(a)
    table(pub,"mechanism",pd.concat(mechanisms,ignore_index=True))
    write(pub/"identities.json",identities);write(pub/"permission_witnesses.json",witnesses)
    completed=list((R/"queue").glob("*.completed.json"))
    write(pub/"scope.json",dict(seed=2025,training_endpoints=5,score_banks=6,
        initial_source_training_repeated=False,shared_source_continuation_endpoints=1,
        target_training_endpoints=4,F_retrained=False,query_training_labels=False,
        completed_jobs=len(completed),job_process_seconds=sum(json.loads(p.read_text())["seconds"] for p in completed),
        collect_seconds=time.perf_counter()-start,development_exposure=True,
        witness="zero-step exact parent; read states fixed; read backward and encoder/head updates live"))

if __name__=="__main__":collect()
