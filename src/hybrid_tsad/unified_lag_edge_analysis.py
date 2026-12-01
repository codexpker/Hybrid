"""Post-seal decomposition and support-gradient diagnostics for the fixed revision."""
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .left_decoder_context_metrics import AUTHOR
from .left_smd_reliability_eval import ranked
from .timeradar_history_deviation_eval import load, position
from .timeradar_history_evaluation import bounds
from .timeradar_history_paper import FROZEN, read
from .timeradar_history_paper_metrics import truth
from .trajectory_evaluation import load_author_metric, save_rows
from .trajectory_experiment import ROLES,dump
from .unified_lag import score
from .native_v_conditioning import sha


def gradients(w,root,domain,scales,version):
    keys,feat=load(root,"unified",domain)
    z=torch.log1p(feat/scales)
    _,base=load(root,"unified","scale")
    mu=torch.quantile(torch.log1p(base/scales)[:,1:],.5,dim=0)
    support=w/FROZEN/domain/"F_support_full_normal_block"
    with np.load(support/"plan.npz") as f:
        ids={k:position(keys,f[k]+ROLES[domain]["U"][0]) for k in ("copy","positive","negative")}
        weight=torch.as_tensor(f["weights"],dtype=z.dtype)
    path=root/"adapt"/domain/"unified/F/tolerance.npz"
    assert sha(path)==read(path.with_name("receipt.json"))["sha256"]
    with np.load(path) as b:
        end=torch.tensor(b["theta"])
    rows=[]
    for stage,theta in (("Z",torch.zeros_like(end)),("F",end)):
        theta=theta.clone().requires_grad_()
        b=.5*theta.tanh()
        n=z[ids["copy"],1:]-mu
        local=F.smooth_l1_loss(n,b.expand_as(n))
        reg=b.square().mean()
        positive=score(z[ids["positive"]],b)
        negative=score(z[ids["negative"]],b)
        assert len(positive)==240
        gap=positive-negative
        rank=(F.softplus(1-gap)*weight).sum(-1).mean()/weight.sum()
        row=dict(version=version,domain=domain,state=stage,plan_steps=len(positive),b_l2=float(b.detach().norm()),
                 weighted_gap=float(((gap*weight).sum(-1).mean()/weight.sum()).detach()))
        for name,term in (("normal_location",local),("regularizer",reg),("ranking",rank)):
            g=torch.autograd.grad(term,theta,retain_graph=True)[0]
            row.update({name:float(term.detach()),name+"_theta_grad_norm":float(g.norm())})
        rows.append(row)
    return rows


def run(w,old,out,phase):
    start=time.monotonic()
    dest=out/"diagnostics"
    dest.mkdir(exist_ok=True)
    root=old if phase=="old" else out
    arm="fixed" if phase=="fixed" else "unified"
    scales=torch.tensor(read((dest/"fixed_scale.json") if phase=="fixed" else
                             root/"source/unified/scale.json")["scale"])
    rows=[]
    grad=[]
    metric=load_author_metric(w/AUTHOR)
    archived=list(csv.DictReader((old/"metrics.csv").open()))
    for domain in ("PSM","SWAT"):
        ix,raw=load(root,arm,domain)
        z=torch.log1p(raw/scales)
        zv=score(z,torch.zeros_like(z[0,1:]))
        relation=(F.softplus(z[:,1:])-np.log(2.)).mean(1)/2
        torch.testing.assert_close(zv,relation+.5*z[:,0])
        labels=truth(w,domain)
        for panel,mode in (("public","Z"),("query","U")):
            keys=np.arange(*bounds(domain,mode))
            take=position(ix,keys)
            by=next(r for r in archived if (r["domain"],r["arm"],r["mode"],r["panel"])==
                    (domain,"native","Z",panel))
            rows.append(dict(phase=phase,domain=domain,panel=panel,component="native_V",start=keys[0],
                              stop=keys[-1]+1,points=len(keys),positives=int(labels[keys].sum()),
                              **{k:by[k] for k in ("AP","ROC_AUC","VUS_PR","VUS_ROC")}))
            np.testing.assert_equal([int(by["start"]),int(by["stop"])],[keys[0],keys[-1]+1])
            if phase!="fixed":
                with np.load(root/"banks"/domain/f"unified_Z_{panel}.npz") as bank:
                    np.testing.assert_array_equal(bank["index"],keys)
                    np.testing.assert_allclose(bank["score"],zv[take].numpy(),atol=2e-6,rtol=2e-5)
            for name,values in (("candidate_V",raw[:,0]),("relation",relation),("S",zv)):
                if phase=="fixed" and name=="candidate_V":
                    original=next(r for r in csv.DictReader((dest/"components_old.csv").open()) if
                              (r["domain"],r["panel"],r["component"])==(domain,panel,name))
                    rows.append(dict(original,phase=phase))
                    continue
                if phase!="fixed" and name=="S":
                    # The sealed composite was reproduced immediately above.
                    m=next(r for r in csv.DictReader((root/"metrics.csv").open()) if
                           (r["domain"],r["arm"],r["panel"],r["mode"])==(domain,"unified",panel,"Z"))
                    stats={k:m[k] for k in ("AP","ROC_AUC","VUS_PR","VUS_ROC")}
                    err=float(m["max_AP_ROC_error"])
                else:
                    stats,err=ranked(labels[keys],values[take].numpy(),metric)
                rows.append(dict(phase=phase,domain=domain,panel=panel,component=name,
                      start=keys[0],stop=keys[-1]+1,points=len(keys),positives=int(labels[keys].sum()),
                      max_AP_ROC_error=err,**stats))
        if phase!="fixed":
            grad.extend(gradients(w,root,domain,scales,phase))
    if grad:
        save_rows(dest/f"support_{phase}.csv",grad)
    save_rows(dest/f"components_{phase}.csv",rows)
    dump(dest/f"analysis_{phase}.json",dict(cpu_wall_seconds=time.monotonic()-start))


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    run(*(Path(s).resolve() for s in sys.argv[1:4]),sys.argv[4])
