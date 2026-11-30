"""Seal fixed metrics on authorized supports, then evaluate the common public and QUERY grids."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch

from .left_decoder_context_metrics import AUTHOR
from .left_smd_reliability_eval import ranked
from .native_v_conditioning import sha
from .timeradar_history_deviation_eval import adapt, coordinates, load, position, scale, score
from .timeradar_history_paper import DEV, PAPER, SMD, read
from .timeradar_history_paper_metrics import truth
from .timeradar_history_smd import LABEL_MANIFEST, OLD, labels_for
from .timeradar_history_source_budget_metrics import csv_rows
from .timeradar_history_source_config import ARCHIVE
from .trajectory_evaluation import load_author_metric, save_rows
from .trajectory_experiment import dump


DUAL=("PSM","SWAT")


def seal(w,out,dev):
    binding=read(out/"binding.json")
    entities=binding["entities"]
    archive=csv_rows(w/ARCHIVE/"entity.csv")
    axes={r["task"]:(int(r["start"]),int(r["stop"])) for r in archive
          if r["panel"]=="public_common" and r["method"]=="official"}
    manifest=[]
    calibrations=[]
    def bank(name,arm,mode,panel,idx,s):
        path=out/"banks"/name/f"{arm}_{mode}_{panel}.npz"
        path.parent.mkdir(exist_ok=True,parents=True)
        assert len(idx)==len(s) and np.all(np.diff(idx)==1) and torch.isfinite(s).all()
        np.savez_compressed(path,index=idx,available=idx,history_start=idx-611,score=s.numpy())
        manifest.append(dict(entity=name,arm=arm,stage=mode,panel=panel,path=str(path.relative_to(out)),
                             sha256=sha(path),start=int(idx[0]),stop=int(idx[-1])+1,points=len(idx)))
    uniform=torch.full((64,),1/64)
    with np.load(w/SMD/"plans.npz") as p:
        plans={k:p[k] for k in p.files}
    for fold,root,arm,names in [
        *(("tep_hai",out/"tep_hai",a,sorted(entities)) for a in ("full","null","copy","initial")),
        *(("tep_smd",out/"tep_smd",a,DUAL) for a in ("self_history","fine_history")),
        ("tep_smd",dev,"full",DUAL)]:
        calibration_keys, calibration_raw=load(root,arm,"scale")
        with np.load(w/(SMD if fold=="tep_hai" else DEV)/"plans.npz") as cal_plan:
            cal_rows=cal_plan["source"][:2].reshape(-1,3)
        ab=scale(calibration_raw[position(calibration_keys,cal_rows[None])[0]])
        calibrations.append(dict(fold=fold,arm=arm,V=float(ab[0]),deviation=float(ab[1])))
        if fold=="tep_hai" and arm in ("full","null"):
            keys,raw=load(root,arm,"replay")
            replay=coordinates(torch.cat((raw,calibration_raw)),ab)
            replay_plan=position(np.concatenate((keys,calibration_keys)),plans["replay"])
        for name in names:
            spec=entities.get(name,{})
            if arm=="initial" and not spec["eligible"]:
                continue
            keys,raw=load(root,arm,name)
            data=coordinates(raw,ab)
            z=score(data,uniform)
            q=(spec["query"] if fold=="tep_hai" else read(dev/"axes.json")[name]["query"])
            for panel,limits in (("public",axes[name]),("query",q)):
                if arm=="initial":
                    continue
                chosen=np.arange(*limits)
                lookup=position(keys,chosen)
                if root!=dev:
                    bank(name,arm,"Z",panel,chosen,z[lookup])
                else:
                    with np.load(dev/"banks"/name/f"full_Z_{panel}.npz") as old:
                        np.testing.assert_array_equal(chosen,old["index"])
                        np.testing.assert_array_equal(z[lookup].numpy(),old["score"])
                if arm=="full":
                    bank(name,arm,"V_only",panel,chosen,raw[lookup,0])
                    bank(name,arm,"relation_only",panel,chosen,(data[1]@uniform)[lookup])
            if fold!="tep_hai" or arm=="copy":
                continue
            qi=np.arange(*q)
            ix=position(keys,qi)
            qdata=tuple(v[ix] for v in data)
            dest=out/"adapt"/name/arm
            if arm in ("full","null"):
                uk=np.unique(plans[name])+99
                assert uk.min()-611>=spec["U"][0] and uk.max()<spec["U"][1]
                target_data=coordinates(raw[position(keys,uk)],ab)
                weight=adapt(dest/"U","U",replay,replay_plan,target_data,position(uk,plans[name]+99))
                bank(name,arm,"U","query",qi,score(qdata,weight))
            if spec["eligible"]:
                path=w/PAPER/name/"F_support_full_normal_block/plan.npz"
                assert sha(path)==spec["support_plan"]
                fk=np.array(spec["support_ends"])
                fdata=coordinates(raw[position(keys,fk)],ab)
                with np.load(path) as p:
                    n=position(fk,p["copy"])
                    plan={k:position(fk,p[k]) for k in ("positive","negative")}
                    plan["weights"]=torch.as_tensor(p["weights"],dtype=torch.float32)
                for mode in (("F","normal") if arm=="full" else ("F",)):
                    weight=adapt(dest/mode,mode,fdata,n,fdata,plan)
                    bank(name,arm,mode,"query",qi,score(qdata,weight))
    save_rows(out/"bank_manifest.csv",manifest)
    save_rows(out/"calibration.csv",calibrations)
    assert len(list((out/"adapt").glob("*/*/U/receipt.json")))==56
    assert len(list((out/"adapt").glob("*/*/*/receipt.json")))==96


def evaluate_entity(name, *, w,out,banks):
    if name in DUAL:
        y=truth(w,name)
    else:
        p=w/OLD/"evaluation_manifest_full28.json"
        assert sha(p)==LABEL_MANIFEST
        y=labels_for(w,name,read(p))
    metric=load_author_metric(w/AUTHOR)
    rows=[]
    for r in banks:
        if r["entity"]!=name:
            continue
        f=out/r["path"]
        assert sha(f)==r["sha256"]
        with np.load(f) as z:
            idx,s=z["index"],z["score"]
            np.testing.assert_array_equal(idx,np.arange(int(r["start"]),int(r["stop"])))
            np.testing.assert_array_equal(z["available"],idx)
            np.testing.assert_array_equal(z["history_start"],idx-611)
            m,error=ranked(y[idx],s,metric)
        rows.append({**r,"positives":int(y[idx].sum()),"AP_ROC_error":error,**m})
    return rows


def evaluate(w,out,dev,workers):
    assert read(out/"queue_status.json")["complete"]
    start=time.monotonic()
    seal(w,out,dev)
    sealed=time.monotonic()
    banks=csv_rows(out/"bank_manifest.csv")
    # All trainable states and score banks are closed before the label-reading workers start.
    names=list(dict.fromkeys(r["entity"] for r in banks))
    run=partial(evaluate_entity,w=w,out=out,banks=banks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[r for group in pool.map(run,names) for r in group]
    # Full dev rows and external public rows carry the original calibration and timing identities.
    for r in csv_rows(dev/"metrics.csv"):
        rows.append({**r,"entity":r["domain"]})
    for r in csv_rows(w/ARCHIVE/"entity.csv"):
        if r["dataset"]=="SMD" and r["panel"]=="public_common" and r["method"] in (
                "official","native_240","history_240","LEFT","PCA","CATCH","DADA","TimeRCD","Level deviation"):
            rows.append({**r,"entity":r["task"],"arm":r["method"],"stage":"archive","panel":"public"})
    save_rows(out/"entity.csv",rows)
    dump(out/"evaluation.json",dict(bank_count=len(banks),endpoints=96,workers=workers,
         seal_seconds=sealed-start,evaluation_wall_seconds=time.monotonic()-sealed))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("workspace","out","dev"):
        p.add_argument(k,type=Path)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(1)
    evaluate(a.workspace,a.out,a.dev,a.workers)
