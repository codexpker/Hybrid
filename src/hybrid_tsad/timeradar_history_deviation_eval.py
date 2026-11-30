"""Fit the bounded metric from frozen features, seal scores, then read QUERY labels."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .left_decoder_context_metrics import AUTHOR
from .left_smd_reliability_eval import ranked
from .native_v_conditioning import sha
from .timeradar_history_paper import DEV, FROZEN, read, scoring_input
from .timeradar_history_paper_metrics import truth
from .timeradar_history_smd import METRICS, array_hash
from .timeradar_history_source_budget_metrics import csv_rows
from .timeradar_history_source_config import ARCHIVE
from .trajectory_evaluation import load_author_metric, save_rows
from .trajectory_experiment import dump


def load(root, arm, role):
    folder=root/"features"/arm/role
    receipts=sorted((read(p) for p in folder.glob("*.json")),key=lambda r:r["part"])
    assert receipts and len(receipts)==receipts[0]["parts"]
    keys, values=[],[]
    for i,r in enumerate(receipts):
        path=folder/f"{i}.npz"
        assert r["part"]==i and sha(path)==r["sha256"] and r["parent"]==receipts[0]["parent"]
        with np.load(path) as z:
            keys.append(z["keys"])
            values.append(z["features"])
    return np.concatenate(keys), torch.from_numpy(np.concatenate(values))


def position(keys, plan):
    if keys.ndim==1:
        i=np.searchsorted(keys,plan)
        np.testing.assert_array_equal(keys[i],plan)
        return i
    lookup={tuple(row):i for i,row in enumerate(keys)}
    return np.array([[lookup[tuple(row)] for row in batch] for batch in plan])


def scale(values):
    return np.maximum([np.median(values[:,0].numpy()),np.median(values[:,1:].mean(1).numpy())],1e-6)


def coordinates(x, ab):
    left,right=x[:,1:].split(64,dim=1)
    v=torch.log1p(x[:,0]/float(ab[0]))
    return v,(left+right)/(2*float(ab[1])),F.smooth_l1_loss(
        (left-right)/float(ab[1]),torch.zeros_like(left),reduction="none")


def weights(beta):
    return 0.5/64+0.5*beta.softmax(0)


def score(data,w):
    v,t,_=data
    return (v+t@w)*0.5


def anchor(data,w):
    return ((data[1]@(w-1/64))*0.5).square().mean()


def adapt(dest,mode,normal,normal_plan,second,plan):
    tick=time.monotonic()
    beta=torch.zeros(64,requires_grad=True)
    opt=torch.optim.AdamW([beta],lr=.01,betas=(.9,.95),weight_decay=0)
    steps=2000 if mode=="U" else 240
    curve=[]
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=.01*min(1,(i+1)/(steps//10))
        w=weights(beta)
        n=tuple(x[normal_plan[i]] for x in normal)
        if mode=="U":
            diff=second[2][plan[i]]
            loss=(diff@w).mean()+anchor(n,w)
        else:
            loss=(n[2]@w).mean()+anchor(n,w)
            if mode!="normal":
                p=score(tuple(x[plan["positive"][i]] for x in second),w)
                q=score(tuple(x[plan["negative"][i]] for x in second),w)
                risk=F.softplus(1-p+q)
                loss=loss+(risk*plan["weights"]).sum()/plan["weights"].sum()
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(beta.grad).all()
        opt.step()
        if i==0 or (i+1)%40==0:
            curve.append(dict(step=i+1,loss=float(loss.detach())))
    w=weights(beta.detach())
    dest.mkdir(parents=True,exist_ok=True)
    np.savez(dest/"metric.npz",beta=beta.detach().numpy(),w=w.numpy())
    dump(dest/"receipt.json",dict(steps=steps,mode=mode,seconds=time.monotonic()-tick,
         weight_distance=float((w-1/64).norm()),weight_min=float(w.min()),weight_max=float(w.max()),
         sha256=sha(dest/"metric.npz"),curve=curve))
    return w


def seal(w,out):
    with np.load(w/DEV/"plans.npz") as z:
        plans={k:z[k] for k in z.files}
    axes={}
    for domain in ("PSM","SWAT"):
        x,a,bounds=scoring_input(w,domain,"public")
        q,origin,query=scoring_input(w,domain,"F")
        assert array_hash(x[origin-a:origin-a+len(q)])==array_hash(q) and query[0]-611>=origin
        axes[domain]=dict(public=list(bounds),query=list(query),public_sha=array_hash(x),query_sha=array_hash(q))
    banks=[]
    def emit(domain,arm,stage,panel,index,value):
        dest=out/"banks"/domain
        dest.mkdir(parents=True,exist_ok=True)
        path=dest/f"{arm}_{stage}_{panel}.npz"
        np.savez_compressed(path,index=index,score=value.numpy(),history_start=index-611,available=index)
        banks.append(dict(domain=domain,arm=arm,stage=stage,panel=panel,path=str(path.relative_to(out)),
                          points=len(index),sha256=sha(path)))
    for arm in ("full","null","copy","initial"):
        ab=scale(load(out,arm,"scale")[1])
        dump(out/f"scale_{arm}.json",dict(V=ab[0].item(),gram=ab[1].item()))
        if arm in ("full","null"):
            rk,rv=load(out,arm,"replay")
            replay=coordinates(rv,ab)
            source_indices=position(rk,plans["replay"])
        for domain in ("PSM","SWAT"):
            index,raw=load(out,arm,domain)
            panel="query" if arm=="initial" else "public"
            np.testing.assert_array_equal(index,np.arange(*axes[domain][panel]))
            data=coordinates(raw,ab)
            z=score(data,torch.full((64,),1/64))
            a,b=axes[domain]["query"]
            keep=(index>=a)&(index<b)
            qix=index[keep]
            if arm!="initial":
                emit(domain,arm,"Z","public",index,z)
                emit(domain,arm,"Z","query",qix,z[keep])
            qdata=tuple(x[keep] for x in data)
            if arm=="copy":
                continue
            if arm!="initial":
                uk,uv=load(out,arm,domain+"_U")
                ui=position(uk,plans[domain]+99)
                metric=adapt(out/"adapt"/domain/arm/"U","U",replay,source_indices,coordinates(uv,ab),ui)
                emit(domain,arm,"U","query",qix,score(qdata,metric))
            fk,fv=load(out,arm,domain+"_F")
            fdata=coordinates(fv,ab)
            support=w/FROZEN/domain/"F_support_full_normal_block"
            assert sha(support/"plan.npz")==read(support/"support.json")["plan_sha256"]
            with np.load(support/"plan.npz") as p:
                fc=position(fk,p["copy"])
                fp={k:position(fk,p[k]) for k in ("positive","negative")}
                fp["weights"]=torch.as_tensor(p["weights"],dtype=torch.float32)
            for mode in (("F","normal") if arm=="full" else ("F",)):
                metric=adapt(out/"adapt"/domain/arm/mode,mode,fdata,fc,fdata,fp)
                emit(domain,arm,mode,"query",qix,score(qdata,metric))
    save_rows(out/"bank_manifest.csv",banks)
    dump(out/"axes.json",axes)
    assert len(banks)==24 and len(list((out/"adapt").glob("*/*/*/receipt.json")))==12


def evaluate(w,out):
    refs=csv_rows(w/ARCHIVE/"entity.csv")
    metric=load_author_metric(w/AUTHOR)
    rows=[]
    for domain in ("PSM","SWAT"):
        y=truth(w,domain)
        for r in csv_rows(out/"bank_manifest.csv"):
            if r["domain"]!=domain:
                continue
            path=out/r["path"]
            assert sha(path)==r["sha256"]
            with np.load(path) as z:
                ix,s=z["index"],z["score"]
                m,error=ranked(y[ix],s,metric)
            rows.append(dict(domain=domain,arm=r["arm"],stage=r["stage"],panel=r["panel"],
                points=len(ix),positives=int(y[ix].sum()),start=int(ix[0]),stop=int(ix[-1])+1,
                AP_ROC_error=error,bank_sha256=r["sha256"],**m))
        for r in refs:
            if r["task"]!=domain or r["panel"]!="public_common" or r["method"] not in (
                    "official","native_240","history_240","LEFT","DADA","TimeRCD","PCA","CATCH","Level deviation"):
                continue
            assert [int(r["start"]),int(r["stop"])]==read(out/"axes.json")[domain]["public"]
            rows.append(dict(domain=domain,arm=r["method"],stage="archive",panel="public",
                 seed=r["seed"],points=r["points"],start=r["start"],stop=r["stop"],permission=r["permission"],
                 timing=r["timing"],**{k:r[k] for k in METRICS}))
    save_rows(out/"metrics.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("workspace",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    assert read(a.out/"queue_status.json")["complete"]
    seal(a.workspace,a.out)
    evaluate(a.workspace,a.out)
