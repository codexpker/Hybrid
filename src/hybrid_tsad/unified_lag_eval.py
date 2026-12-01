"""Fit target tolerances from sealed features, then evaluate the frozen banks."""
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .native_v_conditioning import sha
from .left_smd_reliability_eval import ranked
from .left_decoder_context_metrics import AUTHOR
from .timeradar_history_deviation_eval import load, position
from .timeradar_history_paper import FROZEN, read
from .timeradar_history_evaluation import bounds
from .timeradar_history_paper_metrics import truth
from .timeradar_history_smd import METRICS
from .timeradar_history_smd import array_hash
from .trajectory_experiment import ROLES, dump
from .trajectory_evaluation import load_author_metric, save_rows
from .unified_lag import score


def adapt(out, mode, z, plan, reference, replay=None, replay_index=None):
    start=time.monotonic()
    binding={"mode":mode,"features":array_hash(z.numpy()),"reference":array_hash(reference.numpy()),
             "plan":{k:array_hash(np.asarray(v)) for k,v in plan.items()}}
    if replay is not None:
        binding.update(replay=array_hash(replay.numpy()),replay_index=array_hash(replay_index))
    if (out/"receipt.json").is_file():
        old=read(out/"receipt.json")
        assert old["inputs"]==binding and old["sha256"]==sha(out/"tolerance.npz")
        with np.load(out/"tolerance.npz") as cache:
            return torch.from_numpy(cache["b"])
    theta=torch.zeros(6,requires_grad=True)
    opt=torch.optim.AdamW([theta],lr=.01,betas=(.9,.95),weight_decay=0)
    steps=2000 if mode=="U" else 240
    curve=[]
    ref=reference[None,:]
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=.01*min(1,(i+1)/(steps//10))
        b=.5*theta.tanh()
        normal=z[plan["copy"][i],1:]-ref
        loss=F.smooth_l1_loss(normal,b.expand_as(normal))+b.square().mean()
        if mode=="U":
            source=replay[replay_index[i],1:]-ref
            loss=loss+F.smooth_l1_loss(source,b.expand_as(source))
        elif mode=="F":
            a=score(z[plan["positive"][i]],b)
            n=score(z[plan["negative"][i]],b)
            weight=plan["weights"]
            loss=loss+(F.softplus(1+n-a)*weight).sum()/weight.sum()
        loss.backward()
        assert torch.isfinite(theta.grad).all()
        opt.step()
        if i==0 or (i+1)%40==0:
            curve.append(dict(step=i+1,objective=float(loss.detach())))
    b=.5*theta.detach().tanh()
    out.mkdir(parents=True,exist_ok=True)
    np.savez(out/"tolerance.npz",theta=theta.detach().numpy(),b=b.numpy(),source_median=reference.numpy())
    dump(out/"receipt.json",dict(steps=steps,mode=mode,seconds=time.monotonic()-start,
          delta_l2=float(b.norm()),sha256=sha(out/"tolerance.npz"),curve=curve,inputs=binding))
    return b


def read_native(w,out,d,mode):
    root=(w/"results/timeradar_history_source_config_v1/tep_hai/240/scores/public" if mode=="Z"
          else out/"native_readout"/mode/"scores/F")/d/"native"
    parent=read(out/"binding.json")["native_source"] if mode=="Z" else read(out/d/(
        "native" if mode=="U" else "F_native_full_normal_block")/"receipt.json")["sha256"]
    pieces=sorted(root.glob("*.json"),key=lambda p:int(p.stem))
    assert pieces and len(pieces)==read(pieces[0])["parts"]
    idx,vals=[],[]
    for i,p in enumerate(pieces):
        r=read(p)
        assert r["part"]==i and r["checkpoint_sha256"]==parent and sha(p.with_suffix(".npz"))==r["score_sha256"]
        with np.load(p.with_suffix(".npz")) as v:
            np.testing.assert_array_equal(v["available"],v["index"])
            idx.append(v["index"]);vals.append(v["score"])
    ix=np.concatenate(idx)
    np.testing.assert_array_equal(ix,np.arange(*bounds(d,"Z" if mode=="Z" else "U")))
    return ix,np.concatenate(vals)


def run(w,out,only=None):
    tic=time.monotonic()
    scales=torch.tensor(read(out/"source/unified/scale.json")["scale"])
    with np.load(out/"plans.npz") as p:
        plans={k:p[k] for k in p.files}
    banks=[]
    def emit(d,arm,mode,panel,ix,val):
        bank=out/"banks"/d/f"{arm}_{mode}_{panel}.npz"
        bank.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(bank,index=ix,score=np.asarray(val),available=ix,history_start=ix-611,current_start=ix-99)
        assert np.isfinite(np.asarray(val)).all()
        banks.append(dict(domain=d,arm=arm,mode=mode,panel=panel,start=int(ix[0]),stop=int(ix[-1])+1,
                          points=len(ix),path=str(bank.relative_to(out)),sha256=sha(bank)))
    for arm in ("unified","initial"):
        if only and arm!=only[0]:
            continue
        _,base=load(out,arm,"scale")
        mu=torch.quantile(torch.log1p(base/scales)[:,1:],.5,dim=0)
        if arm=="unified":
            rk,r=load(out,arm,"replay")
            replay=torch.log1p(r/scales)
            ri=position(rk,plans["replay"])
        for d in ("PSM","SWAT"):
            if only and d!=only[1]:
                continue
            keys,feat=load(out,arm,d)
            z=torch.log1p(feat/scales)
            q=np.arange(*bounds(d,"U"))
            qi=position(keys,q)
            support=w/FROZEN/d/"F_support_full_normal_block"
            origin=ROLES[d]["U"][0]
            with np.load(support/"plan.npz") as p:
                training_ends=np.unique(np.concatenate([p[k].ravel()+origin for k in ("copy","positive","negative")]))
                fz=z[position(keys,training_ends)]
                f={k:position(training_ends,p[k]+origin) for k in ("copy","positive","negative")}
                f["weights"]=torch.as_tensor(p["weights"],dtype=z.dtype)
            if arm=="unified":
                np.testing.assert_array_equal(keys,np.arange(*bounds(d,"Z")))
                zero=torch.zeros(6)
                zv=score(z,zero)
                emit(d,arm,"Z","public",keys,zv)
                emit(d,arm,"Z","query",q,zv[qi])
                target_ends=np.unique(plans[d]+99+origin)
                assert target_ends.min()-611>=origin and target_ends.max()<ROLES[d]["U"][1]
                uz=z[position(keys,target_ends)]
                ui=position(target_ends,plans[d]+99+origin)
                b=adapt(out/"adapt"/d/arm/"U","U",uz,{"copy":ui},mu,replay,ri)
                emit(d,arm,"U","query",q,score(z[qi],b))
            for mode in (("F","normal") if arm=="unified" else ("F",)):
                if mode=="normal":
                    only_normal=np.unique(f["copy"])
                    plan={"copy":position(only_normal,f["copy"])}
                    b=adapt(out/"adapt"/d/arm/mode,mode,fz[only_normal],plan,mu)
                else:
                    b=adapt(out/"adapt"/d/arm/mode,mode,fz,f,mu)
                emit(d,arm,mode,"query",q,score(z[qi],b))
    if only:
        return
    for d in ("PSM","SWAT"):
        for mode in ("Z","U","F"):
            ix,val=read_native(w,out,d,mode)
            if mode=="Z":
                emit(d,"native",mode,"public",ix,val)
            q=np.arange(*bounds(d,"U"))
            emit(d,"native",mode,"query",q,val[position(ix,q)])
    save_rows(out/"bank_manifest.csv",banks)
    metric=load_author_metric(w/AUTHOR)
    rows=[]
    ys={d:truth(w,d) for d in ("PSM","SWAT")}
    native_archive=None
    if read(out/"binding.json").get("cross_selection")=="past_strength_stability":
        native_archive=(out/"native_readout").resolve().parent
        previous=read(native_archive/"binding.json")
        current=read(out/"binding.json")
        assert all(current[k]==previous[k] for k in previous)
        with (native_archive/"metrics.csv").open() as f:
            old_native={(r["domain"],r["mode"],r["panel"]):r for r in csv.DictReader(f) if r["arm"]=="native"}
    for b in banks:
        with np.load(out/b["path"]) as z:
            y=ys[b["domain"]][z["index"]]
            if b["arm"]=="native" and native_archive is not None:
                prior=old_native[b["domain"],b["mode"],b["panel"]]
                archived_path=native_archive/prior["path"]
                assert sha(archived_path)==prior["sha256"] and int(prior["positives"])==int(y.sum())
                with np.load(archived_path) as archived:
                    for k in ("index","available","current_start","history_start","score"):
                        np.testing.assert_array_equal(z[k],archived[k])
                m={k:float(prior[k]) for k in METRICS}
                err=float(prior["max_AP_ROC_error"])
            else:
                m,err=ranked(y,z["score"],metric)
        rows.append(dict(**b,positives=int(y.sum()),max_AP_ROC_error=err,**m))
    save_rows(out/"metrics.csv",rows)
    by={(r["domain"],r["arm"],r["mode"],r["panel"]):r for r in rows}
    pairs=[]
    for d in ("PSM","SWAT"):
        comparisons=[("unified","Z","native","Z","public")]
        comparisons.extend(("unified",m,"native",m,"query") for m in ("Z","U","F"))
        comparisons.extend((a,m,a,"Z","query") for a in ("unified","native") for m in ("U","F"))
        comparisons.extend([("unified","F","unified","normal","query"),("unified","F","initial","F","query")])
        for a,m,b,n,p in comparisons:
            left,right=by[d,a,m,p],by[d,b,n,p]
            assert left["start"]==right["start"] and left["stop"]==right["stop"]
            pairs.append(dict(domain=d,panel=p,left=a+"_"+m,right=b+"_"+n,
                              **{k:left[k]-right[k] for k in METRICS}))
    save_rows(out/"paired.csv",pairs)
    dump(out/"evaluation.json",dict(endpoints=len(rows),pairs=len(pairs),seconds=time.monotonic()-tic,
         max_AP_ROC_error=max(r["max_AP_ROC_error"] for r in rows),seed=2025,
         VUS="existing pinned implementation, window=100 and thresholds=250"))


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    run(*(Path(a).resolve() for a in sys.argv[1:3]),only=sys.argv[3:] or None)
