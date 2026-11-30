"""Score the pinned H1 pulse and equal-energy smooth control at their shared event ticks."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from hybrid_tsad.left_multisource import target_inputs
from hybrid_tsad.native_v_conditioning import sha
from hybrid_tsad.timeradar_history_context import record_window
from hybrid_tsad.timeradar_history_deviation import response, restore
from hybrid_tsad.timeradar_history_deviation_eval import coordinates, score
from hybrid_tsad.timeradar_history_paper import read
from hybrid_tsad.timeradar_history_source_budget_metrics import csv_rows
from hybrid_tsad.trajectory_evaluation import save_rows
from hybrid_tsad.trajectory_experiment import dump


@torch.no_grad()
def run(w,out,dev):
    start=time.monotonic()
    bank=w/"results/controlled_complementarity_20261121_v2"
    pinned={r["inputs"]:r["input_sha256"] for r in read(bank/"JOBS.json")}
    assert sha(bank/"CASES.csv")==read(bank/"CPU_GATE.json")["cases_sha256"]
    cases={(r["domain"],r["block"],r["case"]):r for r in csv_rows(bank/"CASES.csv")}
    controls=[r for r in csv_rows(bank/"SMOOTH_CONTROLS.csv") if r["case"].startswith("H1_")]
    assert len(controls)==32
    rows=[]
    calls=0
    for arm in ("full","null"):
        net,ck=restore(w,dev,arm)
        ab=read(dev/f"scale_{arm}.json")
        for name in ("PSM","SWAT"):
            old=w/f"results/native_v_conditioning_20261119_v1/{name}"
            assert sha(old/"SCALER.npz")==read(old/"TASK.json")["scaler_sha256"]
            with np.load(old/"SCALER.npz") as z:
                mean,sd=z["mean"],z["std"]
            _,_,sc,_=target_inputs(w,name)
            for block in range(4):
                p=bank/f"{name}_block{block}.npz"
                assert sha(p)==pinned[p.name]
                with np.load(p) as z:
                    names=z["cases"].tolist()
                    raw=z["values"].astype(np.float64)*sd+mean
                cache={}
                for c in (r for r in controls if r["block"]==str(block) and r["domain"]==name):
                    assert cases[name,str(block),c["case"]]["eligible"]=="True"
                    pair=[]
                    for variant in ("base",c["case"],c["control"]):
                        x=torch.as_tensor(sc.transform(raw[names.index(variant)]).astype(np.float32),device="cuda")
                        values=[]
                        for i in range(int(c["start"]),int(c["stop"])):
                            key=(variant,i)
                            if key not in cache:
                                win=record_window(x,i-99,(0,len(x)),512)
                                y,d=response(net,arm,win)
                                f=torch.cat((y.var(0,correction=1).mean(-1)[0,-1:],
                                             d[:5].mean(0),d[5:].mean(0)))[None]
                                cache[key]=float(score(coordinates(f,(ab["V"],ab["gram"])),
                                                       torch.full((64,),1/64,device=x.device)))
                                calls+=1
                            values.append(cache[key])
                        pair.append(values)
                    rows.extend(dict(domain=name,arm=arm,block=block,case=c["case"],time=i,
                        clean=v,weak=t,smooth=m,input_sha256=pinned[p.name],parent=ck)
                        for i,v,t,m in zip(range(int(c["start"]),int(c["stop"])),*pair))
    save_rows(out/"weak_points.csv",rows)
    metrics=[]
    for domain,arm in dict.fromkeys((r["domain"],r["arm"]) for r in rows):
        groups={key:[] for key in ("clean","weak","smooth")}
        cases_seen=set((r["block"],r["case"]) for r in rows if (r["domain"],r["arm"])==(domain,arm))
        for b,c in sorted(cases_seen):
            rr=[r for r in rows if (r["domain"],r["arm"],r["block"],r["case"])==(domain,arm,b,c)]
            for key in groups:
                groups[key].append(np.mean([r[key] for r in rr]))
        def auc(neg,pos):
            v=np.r_[groups[neg],groups[pos]]
            return roc_auc_score(np.repeat([0,1],len(v)//2),v)
        metrics.append(dict(domain=domain,arm=arm,cases=len(cases_seen),blocks=4,
            weak_vs_clean=auc("clean","weak"),smooth_vs_clean=auc("clean","smooth"),
            weak_vs_smooth=auc("smooth","weak"),paired_mean=float(np.mean(groups["weak"])-np.mean(groups["smooth"])),
            wins=sum(a>b for a,b in zip(groups["weak"],groups["smooth"]))))
    save_rows(out/"weak_summary.csv",metrics)
    dump(out/"weak_cost.json",dict(forwards=calls,seconds=time.monotonic()-start,
        peak_bytes=torch.cuda.max_memory_allocated(),cases_sha256=sha(bank/"CASES.csv"),
        controls_sha256=sha(bank/"SMOOTH_CONTROLS.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("workspace","out","dev"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.workspace,a.out,a.dev)
