"""Fold-bound extraction and training for the fixed multivariate detector."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .left_smd_source import source_pools
from .native_v_conditioning import sha
from .timeradar_history_context import record_window
from .timeradar_history_deviation import fit, response, restore
from .timeradar_history_experiment import get_source, pools
from .timeradar_history_paper import DEV, PAPER, SMD, read, scoring_input
from .timeradar_history_smd import array_hash, load_fold
from .trajectory_experiment import dump


def bind(w, out):
    records, c = load_fold(w, w/SMD)
    plan_path = w/SMD/"plans.npz"
    for role, groups in records.items():
        for samples, specs in zip(groups, c["source_arrays"][role], strict=True):
            for x,s in zip(samples, specs, strict=True):
                assert list(x.shape)==s["shape"] and array_hash(x)==s["numeric_sha256"]
    inherited = read(w/SMD/"source/history/receipt.json")
    assert inherited["plan_sha256"]==sha(plan_path) and inherited["sha256"]==sha(w/SMD/"source/history/selected.pt")
    assert inherited["parent"]==c["parent_sha256"] and inherited["selected_step"]==240
    allowed={r["entity"] for r in read(w/SMD/"F_support_eligibility.json")["domains"] if r["eligible"]}
    assert len(c["entities"])==28 and len(allowed)==10
    entities={}
    with np.load(plan_path) as p:
        for name, spec in c["entities"].items():
            x,origin,(a,b)=scoring_input(w,name,"public")
            assert origin==0 and a==611
            for role in ("U","QUERY"):
                i,j=spec["roles"][role]
                assert array_hash(x[i:j])==spec[role+"_numeric_sha256"]
            u=p[name]+99
            assert array_hash(p[name])==spec["target_window_plan_sha256"] and u.min()>=611
            assert u.max()<spec["roles"]["U"][1] and u.shape==(2000,16)
            ent=dict(public=[a,b], query=spec["query_scored"], U=spec["roles"]["U"],
                     numeric_sha256=array_hash(x),eligible=name in allowed,plan_sha256=array_hash(p[name]))
            if name in allowed:
                path=w/PAPER/name/"F_support_full_normal_block"
                s=read(path/"support.json")
                assert sha(path/"inputs.npz")==s["inputs_sha256"] and sha(path/"plan.npz")==s["plan_sha256"]
                with np.load(path/"inputs.npz") as z:
                    ends=z["ends"]
                    footprints=z["footprints"]
                    for index,end in enumerate(ends):
                        np.testing.assert_array_equal(x[end-611:end+1],footprints[index])
                ent.update(support_ends=ends.tolist(), support_plan=s["plan_sha256"],
                           support_inputs=s["inputs_sha256"],positive_points=s["anomaly_label_points"],
                           normal_points=s["normal_label_points"])
            entities[name]=ent
    out.mkdir(parents=True,exist_ok=True)
    dump(out/"binding.json",dict(entities=entities,plan_sha256=sha(plan_path),copy_parent=inherited["sha256"],
         fold="TEP FaultFree + HAI", source_records={k:[len(g) for g in v] for k,v in records.items()},
         source_contract=sha(w/SMD/"contract.json"),development_plan=sha(w/DEV/"plans.npz")))


@torch.no_grad()
def extract(w, out, fold, arm, task, part, parts):
    start=time.monotonic()
    smd=fold=="tep_hai"
    planroot=SMD if smd else DEV
    dest=out/fold
    net,parent=restore(w,dest,arm,plan_root=planroot)
    meta=read(out/"binding.json")
    if task in ("scale","replay"):
        with np.load(w/planroot/"plans.npz") as plan:
            calibration=np.unique(plan["source"][:2].reshape(-1,3),axis=0)
            keys=calibration
            if task=="replay":
                used={tuple(row) for row in calibration}
                keys=np.asarray([row for row in np.unique(plan["replay"].reshape(-1,3),axis=0)
                                 if tuple(row) not in used])
        data=(source_pools(w) if smd else pools(w))["fit"]
        def window(key):
            return get_source(data,key,"cuda")
    else:
        x,origin,(a,b)=scoring_input(w,task,"public")
        keys=np.arange(a,b)
        if smd:
            spec=meta["entities"][task]
            assert array_hash(x)==spec["numeric_sha256"]
            if arm=="initial":
                keys=np.union1d(spec["support_ends"],np.arange(*spec["query"]))
        values=torch.as_tensor(x,device="cuda")
        def window(key):
            return record_window(values,int(key)-origin-99,(0,len(values)),512)
    folder=dest/"features"/arm/task
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{part}.npz"
    index=keys[len(keys)*part//parts:len(keys)*(part+1)//parts]
    if path.with_suffix(".json").exists():
        r=read(path.with_suffix(".json"))
        assert r["parent"]==parent and r["sha256"]==sha(path) and r["keys_sha256"]==array_hash(index)
        return
    raw=[]
    for key in index:
        y,d=response(net,arm,window(key))
        raw.append(torch.cat((y.var(0,correction=1).mean(-1)[0,-1:],d[:5].mean(0),d[5:].mean(0))))
    array=torch.stack(raw).cpu().numpy()
    assert array.shape==(len(index),129) and np.isfinite(array).all()
    np.savez(path,keys=index,features=array)
    dump(path.with_suffix(".json"),dict(fold=fold,parent=parent,part=part,parts=parts,
        points=len(index),keys_sha256=array_hash(index),sha256=sha(path),seconds=time.monotonic()-start,
        peak_bytes=torch.cuda.max_memory_allocated()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("bind","fit","extract"))
    p.add_argument("workspace",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("fold",choices=("tep_hai","tep_smd"))
    p.add_argument("arm")
    p.add_argument("task")
    p.add_argument("part",type=int)
    p.add_argument("parts",type=int)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.action=="bind":
        bind(a.workspace,a.out)
        return
    smd=a.fold=="tep_hai"
    assert a.arm in (("full","null","copy","initial") if smd else ("self_history","fine_history"))
    if a.action=="fit":
        fit(a.workspace,a.out/a.fold,a.arm,plan_root=SMD if smd else DEV,source_records=source_pools if smd else pools)
    else:
        extract(a.workspace,a.out,a.fold,a.arm,a.task,a.part,a.parts)


if __name__=="__main__":
    main()
