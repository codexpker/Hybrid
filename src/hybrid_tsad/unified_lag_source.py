"""Single shared source fit and calibration. No target arrays or labels are read."""
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .native_v_conditioning import sha, WEIGHT_SHA
from .native_v_replay import optimizer
from .timeradar_history_experiment import get_source, save
from .timeradar_history_paper import SMD,read
from .timeradar_history_smd import load_fold, array_hash
from .trajectory_experiment import dump
from .unified_lag import make_model, score, edited_views


def source_data(w):
    groups, contract=load_fold(w,w/SMD)
    assert contract["source_datasets"]==["TEP FaultFree","HAI 21.03 normal"]
    assert contract["plan_sha256"]==sha(w/SMD/"plans.npz")
    for role in ("fit","select"):
        for group,spec in zip(groups[role],contract["source_arrays"][role],strict=True):
            for record,info in zip(group,spec,strict=True):
                assert array_hash(record)==info["numeric_sha256"]
    return groups


def run(w,out):
    dest=out/"source/unified"
    dest.mkdir(parents=True,exist_ok=True)
    groups=source_data(w)
    with np.load(out/"plans.npz") as p:
        plan,select=p["source"],p["select"]
    revised=read(out/"binding.json").get("cross_selection")=="past_strength_stability"
    m=make_model(w,history_edges=revised)
    opt=optimizer(m)
    tic=time.monotonic()
    def forward(window):
        h,x,meta=window
        return m(h,x,**meta)
    with torch.no_grad():
        raw=torch.stack([forward(get_source(groups["fit"],r,"cuda"))[1] for r in plan[:2].reshape(-1,3)])
        scale=torch.quantile(raw,.5,dim=0).clamp_min(1e-6)
        dump(dest/"scale.json",dict(scale=scale.tolist(),count=len(raw),
            draws_sha256=array_hash(plan[:2]),parent=WEIGHT_SHA))
    def pair(window, seed, verify=False):
        h,x,meta=window
        views=edited_views(x,seed)
        if verify:
            torch.testing.assert_close((views[0]-x).square()+(views[1]-x).square(),
                                       (views[2]-x).square()+(views[3]-x).square())
        scores=torch.stack([score(torch.log1p(m(h,v,**meta)[1]/scale),0.*scale[1:]) for v in views])
        gap=scores[2:]-scores[:2]
        risk=F.softplus(1-gap) if revised else F.softplus(1+scores[:2]-scores[2:])
        return risk.mean(),gap.detach().mean()
    curve=[]
    valid=[]
    best=float("inf")
    for step in range(241):
        if step%40==0:
            with torch.no_grad():
                rows=[]
                for j,r in enumerate(select):
                    win=get_source(groups["select"],r,"cuda")
                    y,feat,order=forward(win)
                    risk,gap=pair(win,79000+j)
                    rows.append([float((y-win[1]).square().mean()),float(risk),float(order),float(gap)])
                copy,risk,order,gap=np.mean(rows,axis=0).tolist()
            valid.append(dict(step=step,copy=copy,proxy_risk=risk,order=order,relative_minus_common=gap))
            if copy<best:
                best=copy
                save(dest/"selected.pt",dict(model=m.state_dict(),step=step,arm="unified"))
            print("SELECT",valid[-1],flush=True)
        if step==240:
            break
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"]=1e-4*min(1,(step+1)/24)
        clean=risk=gap_mean=0.
        for j,r in enumerate(plan[step]):
            win=get_source(groups["fit"],r,"cuda")
            y,raw,order=forward(win)
            error=(y-win[1]).square().mean()
            (error/32).backward()
            clean+=float(error.detach())/32
            if j<2:
                p,gap=pair(win,2025000+2*step+j,step==0)
                if step==j==0:
                    params=[m.filter_slope.weight,m.order_offset.weight,m.history.patch.weight,
                            m.native.decoder.w1]
                    delta=torch.autograd.grad(p,params,retain_graph=True)
                    checks={key:float(g.norm()) for key,g in zip(
                        ("lag_filter","history_order","history_patch","decoder"),delta)}
                    assert all(np.isfinite(x) for x in checks.values())
                    dump(dest/"pair_gradient.json",checks)
                (.1*p/2).backward()
                risk+=float(p.detach())/2
                gap_mean+=float(gap)/2
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        opt.step()
        curve.append(dict(step=step+1,copy=clean,proxy_risk=risk,relative_minus_common=gap_mean))
        if step==0 or (step+1)%40==0:
            dump(dest/"curve.json",curve)
            dump(dest/"select.json",valid)
            print("UPDATE",curve[-1],flush=True)
    dump(dest/"select.json",valid)
    dump(dest/"receipt.json",dict(steps=240,selected_step=min(valid,key=lambda r:(r["copy"],r["step"]))["step"],
        sha256=sha(dest/"selected.pt"),source_fold="tep_hai",parent=WEIGHT_SHA,plan=sha(w/SMD/"plans.npz"),
        seconds=time.monotonic()-tic,peak_bytes=torch.cuda.max_memory_allocated(),seed=2025,
        calibration_windows=64,clean_windows=7680,extra_edited_windows=1920))


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    run(*(Path(a).resolve() for a in sys.argv[1:]))
