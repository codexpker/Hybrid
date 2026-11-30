"""Evaluate the fixed clean, synchronous and split edits on the source SELECT list."""
import argparse
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from hybrid_tsad.timeradar_history_deviation import edits, response, restore
from hybrid_tsad.timeradar_history_deviation_eval import coordinates, load, scale, score
from hybrid_tsad.timeradar_history_experiment import pools, get_source
from hybrid_tsad.timeradar_history_paper import DEV
from hybrid_tsad.trajectory_evaluation import save_rows
from pathlib import Path


@torch.no_grad()
def probe(w, out):
    start=time.monotonic()
    records=pools(w)["select"]
    with np.load(w/DEV/"plans.npz") as plans:
        draws=plans["select"]
    rows=[]
    metrics=[]
    for arm in ("full","null","copy"):
        m,_=restore(w,out,arm)
        ab=scale(load(out,arm,"scale")[1])
        samples=[]
        for i,row in enumerate(draws):
            h,x,meta=get_source(records,row,"cuda")
            v=edits(x,900000+i)
            energy=[float((view-x).square().sum()) for view in v]
            assert abs(sum(energy[:2])-sum(energy[2:])) < 1e-4*max(1.,sum(energy[:2]))
            s=[]
            for view in (x,*v):
                y,d=response(m,arm,(h,view,meta))
                raw=torch.cat([y.var(0,correction=1).mean(-1)[0,-1:],d[:5].mean(0),d[5:].mean(0)])
                s.append(float(score(coordinates(raw[None],ab),torch.full((64,),1/64,device=x.device))[0]))
            samples.append(s)
            rows.append(dict(arm=arm,draw=i,domain=int(row[0]),record=int(row[1]),start=int(row[2]),
                clean=s[0],common_plus=s[1],common_minus=s[2],split_plus=s[3],split_minus=s[4],
                common_energy=sum(energy[:2]),split_energy=sum(energy[2:]),
                paired_energy_error=abs(sum(energy[:2])-sum(energy[2:]))))
        a=np.asarray(samples)
        common=a[:,1:3].reshape(-1)
        split=a[:,3:5].reshape(-1)
        def auc(n,p):
            return roc_auc_score(np.r_[np.zeros(len(n)),np.ones(len(p))],np.r_[n,p])
        advantage=a[:,3:].mean(1)-a[:,1:3].mean(1)
        metrics.append(dict(arm=arm,clean_vs_split=auc(a[:,0],split),clean_vs_common=auc(a[:,0],common),
            common_vs_split=auc(common,split),paired_mean=float(advantage.mean()),wins=int((advantage>0).sum()),
            n=len(a)))
    save_rows(out/"probe.csv",rows)
    save_rows(out/"probe_metrics.csv",metrics)
    print("Probe seconds",time.monotonic()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("workspace",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    probe(a.workspace,a.out)
