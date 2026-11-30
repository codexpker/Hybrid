"""Fixed F, structure and public scoring entries for the TimeRadar study."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .left_multisource import target_inputs
from .left_smd28_author import bindings,checked_data
from .left_smd_targets import normal_scaler
from .native_v_conditioning import WEIGHT_SHA,sha
from .timeradar_history_context import record_window
from .timeradar_history_evaluation import bounds
from .timeradar_history_experiment import ABLATIONS,fit,model
from .timeradar_history_f import fit as fit_f
from .timeradar_history_smd import array_hash,smd_values,verify_bank
from .trajectory_experiment import ROLES,dump,target

DEV=Path("results/timeradar_history_development_v1")
SMD=Path("results/timeradar_history_smd28_v1")
FROZEN=Path("results/timeradar_history_frozen_u_v1")
PAPER=Path("results/timeradar_history_paper_v1")
F_ARMS={"native_F":("native","source",True),"history_F":("history","source",True),
        "no_project_source_F":("history","official",True),"normal_only_F":("history","source",False)}
REVISED_F={"revised_history_F":("history","source",True),
           "revised_no_project_source_F":("history","official",True)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(w,out):
    out.mkdir(exist_ok=False,parents=True)
    (out/"logs").mkdir()
    sealed=w/SMD/"F_support_eligibility.json"
    eligibility=read(sealed)["domains"]
    assert len(eligibility)==28 and len([s for s in eligibility if s["eligible"]])==10
    smd_contract=read(w/SMD/"contract.json")
    supports={}
    for domain in ("PSM","SWAT"):
        path=w/FROZEN/domain/"F_support_full_normal_block"
        assert read(path/"support.json")["normal_endpoints"]==413
        (out/domain).mkdir()
        (out/domain/path.name).symlink_to(path.resolve(),target_is_directory=True)
        supports[domain]=read(path/"support.json")
    for spec in eligibility:
        if not spec["eligible"]:
            continue
        d=spec["entity"]
        dest=out/d/"F_support_full_normal_block"
        dest.mkdir(parents=True)
        lo,hi=spec["U_FIT"]
        assert spec["U_FIT"]==smd_contract["entities"][d]["roles"]["U"]
        assert spec["QUERY"]==smd_contract["entities"][d]["roles"]["QUERY"]
        a,b=(x-lo for x in spec["abnormal_support"])
        n,t=(x-lo for x in spec["normal_support"])
        pe=np.arange(max(a+99,611),b)
        ne=np.arange(n+99,t)
        assert len(pe)==spec["positive_endpoints"] and len(ne)==spec["normal_endpoints"]==413
        rng=[np.random.default_rng(s) for s in np.random.SeedSequence(2025).spawn(3)]
        strata=np.array_split(pe,3)
        assert all(len(g)>0 for g in strata)
        np.savez_compressed(dest/"plan.npz",copy=rng[0].choice(ne,(240,32)),
            positive=np.column_stack([rng[1].choice(g,1200).reshape(240,5) for g in strata]),
            negative=rng[2].choice(ne,(240,15)),weights=np.repeat([len(g) for g in strata],5).astype(np.float64))
        values,_=smd_values(w,smd_contract,d,"U")
        ends=np.unique(np.r_[ne,pe])
        assert ends.min()>=611 and ends.max()<hi-lo
        np.savez_compressed(dest/"inputs.npz",ends=ends,normal_ends=ne,
            footprints=np.stack([values[end-611:end+1] for end in ends]))
        supports[d]={**spec,"status":"ready","plan_sha256":sha(dest/"plan.npz"),
            "inputs_sha256":sha(dest/"inputs.npz"),"normal_label_points":512,"anomaly_label_points":b-a}
        dump(dest/"support.json",supports[d])
    shutil.copyfile(w/DEV/"plans.npz",out/"plans.npz")
    dump(out/"paper_contract.json",dict(tasks=list(supports),support=supports,
        smd_eligibility_sha256=sha(sealed),structure_plans_sha256=sha(out/"plans.npz"),
        F_arms=F_ARMS,source_steps=240,F_steps=240,official_parent=WEIGHT_SHA,seed=2025,
        formal_F_endpoints=36,normal_support_controls=2,structure_source_endpoints=2))
    print("PREPARED",list(supports),flush=True)


def f_checkpoint(out,task,method):
    arm,init,ranking=(F_ARMS | REVISED_F)[method]
    name="F_"+arm+("_official_initialization" if init=="official" else "")+"_full_normal_block"
    if not ranking:
        name+="_normal_only"
    if method in REVISED_F:
        name+="_decoder_rank"
    return out/task/name/"selected.pt"


def fit_task(w,out,task,method):
    if method in ABLATIONS:
        fit(w,out,method)
        return
    arm,init,ranking=(F_ARMS | REVISED_F)[method]
    source=w/(DEV if task in ROLES else SMD)/"source"
    scale=None
    if method in REVISED_F:
        archived=f_checkpoint(w/PAPER,task,method.removeprefix("revised_"))
        prior=read(archived.with_name("receipt.json"))
        support=read(out/task/"F_support_full_normal_block"/"support.json")
        assert sha(archived)==prior["sha256"]
        assert prior["support_plan"]==support["plan_sha256"] and prior["support_values"]==support["inputs_sha256"]
        scale=prior["scale"]
    fit_f(w,out,task,arm,init,"full-normal-block",source_root=source,ranking=ranking,
          rank_decoder_only=method in REVISED_F,expected_scale=scale)


def scoring_input(w,task,panel):
    if task in ("PSM","SWAT"):
        role="QUERY" if panel=="F" else "TEST"
        origin=ROLES[task][role][0]
        _,_,sc,_=target_inputs(w,task)
        x=sc.transform(target(w,task,role)).astype(np.float32)
        return x,origin,bounds(task,"U" if panel=="F" else "Z")
    contract=read(w/SMD/"contract.json")
    spec=contract["entities"][task]
    if panel=="F":
        x,_=smd_values(w,contract,task,"QUERY")
        return x,spec["roles"]["QUERY"][0],tuple(spec["query_scored"])
    rec=bindings(w)[task]
    _,sc=normal_scaler(w,rec,False)
    assert sc.mean_.tolist()==spec["scaler"]["mean"] and sc.scale_.tolist()==spec["scaler"]["scale"]
    x=sc.transform(checked_data(w,rec,"test")).astype(np.float32)
    return x,0,(611,len(x))


def score_target(w,out,task,method,panel,part,parts,*,checkpoint_path=None,identity=None,
                 expected_input_sha256=None):
    started=time.monotonic()
    torch.set_num_threads(1)
    if checkpoint_path is not None:
        arm,path=method,checkpoint_path
    elif panel=="F":
        arm=(F_ARMS | REVISED_F)[method][0]
        path=f_checkpoint(out,task,method)
    elif method in ABLATIONS:
        arm=method
        path=out/"source"/method/"selected.pt"
    elif method=="official":
        arm,path="native",None
    else:
        arm=method
        path=w/SMD/"source"/method/"selected.pt"
    checkpoint=WEIGHT_SHA if path is None else sha(path)
    if path is not None:
        assert checkpoint==read(path.with_name("receipt.json"))["sha256"]
    dest=out/"scores"/panel/task/method
    dest.mkdir(parents=True,exist_ok=True)
    receipt=dest/f"{part}.json"
    bank=dest/f"{part}.npz"
    if receipt.is_file():
        cached=read(receipt)
        assert cached["checkpoint_sha256"]==checkpoint and cached["score_sha256"]==sha(bank)
        assert all(cached.get(k)==v for k,v in (identity or {}).items())
        if expected_input_sha256 is not None:
            assert cached["numeric_input_sha256"]==expected_input_sha256
        return
    x,origin,(lo,hi)=scoring_input(w,task,panel)
    fingerprint=array_hash(x)
    if expected_input_sha256 is not None:
        assert fingerprint==expected_input_sha256
    idx=np.arange(lo+(hi-lo)*part//parts,lo+(hi-lo)*(part+1)//parts)
    scores=np.empty(len(idx),dtype=np.float64)
    reuse=np.zeros(len(idx),dtype=bool)
    archive_sha=None
    if checkpoint_path is None and panel=="public" and task not in ROLES and method in ("native","history"):
        spec=read(w/SMD/"contract.json")["entities"][task]
        query_lo,query_hi=spec["roles"]["QUERY"]
        score_lo,score_hi=spec["query_scored"]
        reuse=(score_lo<=idx)&(idx<score_hi)
        if reuse.any():
            assert array_hash(x[query_lo:query_hi])==spec["QUERY_numeric_sha256"]
            cached,meta=verify_bank(w/SMD,spec,task,method,"Z")
            assert meta["checkpoint_sha256"]==checkpoint
            scores[reuse]=cached[idx[reuse]-score_lo]
            archive_sha=meta["bank_sha256"]
    values=torch.as_tensor(x,device="cuda")
    if not reuse.all():
        m=model(w,arm)
        if path is not None:
            m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["model"])
        raw=[]
        with torch.no_grad():
            for t in idx[~reuse]:
                h,current,meta=record_window(values,int(t)-origin-99,(0,len(values)),512)
                outputs=m(h,current,**meta,bypass=arm=="native")[1]
                raw.append(outputs.var(0,correction=1).mean(-1)[0,-1])
        scores[~reuse]=torch.stack(raw).cpu().numpy()
    assert len(idx) and np.isfinite(scores).all()
    np.savez_compressed(bank,index=idx,score=scores,available=idx,
        history_start=idx-611,current_start=idx-99)
    dump(receipt,dict(part=part,parts=parts,points=len(idx),start=int(idx[0]),stop=int(idx[-1])+1,
        checkpoint_sha256=checkpoint,score_sha256=sha(bank),numeric_input_sha256=fingerprint,
        forwarded_points=int((~reuse).sum()),reused_points=int(reuse.sum()),archived_Z_sha256=archive_sha,
        seconds=time.monotonic()-started,peak_bytes=torch.cuda.max_memory_allocated(),labels_read=False,
        **(identity or {})))
    print("SCORED",panel,task,method,part,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","fit","score"))
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--task")
    p.add_argument("--method")
    p.add_argument("--panel",choices=("F","public","structure"))
    p.add_argument("--part",type=int,default=0)
    p.add_argument("--parts",type=int,default=1)
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.workspace,a.output)
    elif a.action=="fit":
        fit_task(a.workspace,a.output,a.task,a.method)
    else:
        assert 0<=a.part<a.parts
        score_target(a.workspace,a.output,a.task,a.method,a.panel,a.part,a.parts)


if __name__=="__main__":
    main()
