"""Paired mechanism readouts on archived draws and a prespecified disjoint bank."""
import csv
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .timeradar_history_context import record_window
from .timeradar_history_experiment import get_source
from .timeradar_history_paper import read
from .trajectory_evaluation import save_rows
from .trajectory_experiment import dump
from .unified_lag import lag_features, make_model, score
from .unified_lag_features import restore
from .unified_lag_probe import generate
from .unified_lag_source import source_data


def specification():
    return [(25,4,912520+i,"archived") for i in range(32)]+[
        (31,4,913120+i,"archived") for i in range(32)]+[
        (c,l,1202000+c*1000+l*100+i,"fresh") for c in (25,31) for l in (1,4,8) for i in range(16)]


def known(x,lag):
    n=x.shape[1]//2
    curves=[]
    for end in (416,448,480,512,612):
        a=x[end-16:end,n:2*n]
        b=x[end-16-lag:end-lag,:n]
        a=a-a.mean(0)
        b=b-b.mean(0)
        curves.append((a*b).sum(0)/np.sqrt((.001+(a*a).sum(0))*(.001+(b*b).sum(0))))
    return np.abs(curves[-1]-np.mean(curves[:4],axis=0)).mean()


@torch.no_grad()
def run(w,out,old,stage):
    records=read(out/"simulation_plan.json")
    assert records==[list(s) for s in specification()]
    dest=out/"diagnostics"
    dest.mkdir(exist_ok=True)
    original_scale=torch.tensor(read(old/"source/unified/scale.json")["scale"],device="cuda")
    if stage=="fixed":
        init=make_model(w,history_edges=True)
        groups=source_data(w)["fit"]
        with np.load(out/"plans.npz") as f:
            data=f["source"][:2].reshape(-1,3)
        vals=[]
        for draw in data:
            h,x,m=get_source(groups,draw,"cuda")
            vals.append(init(h,x,**m)[1])
        scale=torch.stack(vals).quantile(.5,dim=0).clamp_min(1e-6)
        dump(dest/"fixed_scale.json",dict(scale=scale.tolist(),count=len(vals)))
        net,_=restore(w,old,"unified")
        net.history_edges=True
    else:
        net,_=restore(w,out,"unified")
        scale=torch.tensor(read(out/"source/unified/scale.json")["scale"],device="cuda")
        torch.testing.assert_close(scale,torch.tensor(read(dest/"fixed_scale.json")["scale"],device="cuda"))
    rows=[]
    for c,lag,seed,bank in records:
        for variant,x in generate(c,seed,lag).items():
            h,v,m=record_window(torch.tensor(x,dtype=torch.float32,device="cuda"),512,(0,612),512)
            _,r,_=net(h,v,**m)
            j=(1,4,8).index(lag)*2+2
            if stage=="fixed":
                slope=.25*net.filter_slope(net.history(h)[1]).squeeze(-1).tanh()
                raw=lag_features(h,v,torch.zeros_like(slope))
                filtered=lag_features(h,v,slope)
                for key,features,a in (("old",torch.cat((r[:1],filtered)),original_scale),
                                       ("fixed",r,scale)):
                    z=torch.log1p(features/a)
                    s=score(z,torch.zeros_like(z[1:]))
                    rows.append(dict(bank=bank,width=c,lag=lag,seed=seed,edit=variant,arm=key,
                          known=known(x,lag),unfiltered_old=float(raw[j-1]),cross=float(features[j]),
                          V=float(.5*z[0]),relation=float(s-.5*z[0]),S=float(s)))
            else:
                z=torch.log1p(r/scale)
                s=score(z,torch.zeros_like(z[1:]))
                rows.append(dict(bank=bank,width=c,lag=lag,seed=seed,edit=variant,arm=stage,
                                 cross=float(r[j]),V=float(.5*z[0]),relation=float(s-.5*z[0]),S=float(s)))
    save_rows(dest/f"probe_{stage}_points.csv",rows)
    result=[]
    for bank,c,lag,arm in sorted({(r["bank"],r["width"],r["lag"],r["arm"]) for r in rows}):
        subset=[r for r in rows if (r["bank"],r["width"],r["lag"],r["arm"])==(bank,c,lag,arm)]
        by={(r["seed"],r["edit"]):r for r in subset}
        seeds=sorted(set(k[0] for k in by))
        edits=sorted(set(k[1] for k in by))
        for a,b in [(v,"clean") for v in edits if v!="clean"]+[("cross_shift","energy_common"),
                   ("weak_pulse","weak_common"),("self_alternation","energy_smooth")]:
            for metric in ("known","unfiltered_old","cross","V","relation","S"):
                if metric not in subset[0]:
                    continue
                u=np.array([by[k,a][metric] for k in seeds]);v=np.array([by[k,b][metric] for k in seeds])
                result.append(dict(bank=bank,width=c,lag=lag,arm=arm,positive=a,control=b,coordinate=metric,
                    n=len(seeds),auc=roc_auc_score(np.repeat([1,0],len(seeds)),np.r_[u,v]),
                    mean_difference=(u-v).mean(),wins=int((u>v).sum())))
    save_rows(dest/f"probe_{stage}.csv",result)


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    run(*(Path(s).resolve() for s in sys.argv[1:4]),sys.argv[4])
