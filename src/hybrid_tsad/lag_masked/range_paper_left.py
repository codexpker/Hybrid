"""Re-evaluate archived multi-source LEFT on the C QUERY intersections."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .data import Target, digest, tasks
from .external_common_axis import subset_metrics
from .range_restoration import read
from ..native_fraction.measure import labels

ROOT = Path("results/lag_masked_range_paper_v1/left")
ARCHIVES = (Path("results/lag_masked_range_restoration_v1/banks"),
            Path("results/lag_masked_range_confirmation_v1/banks/2025"),
            Path("results/lag_masked_range_u_repeat_v1/banks/2025"))


def original(task, arm, stage):
    paths=[root/arm/task/stage for root in ARCHIVES]
    for folder in paths:
        if not (folder/"receipt.json").exists():
            continue
        receipt=read(folder/"receipt.json")
        if "query" not in receipt["input"]["panels"]:
            continue
        assert digest(folder/"scores.npz")==receipt["bank"]
        a,b=receipt["input"]["panels"]["query"]
        with np.load(folder/"scores.npz") as data:
            score=data[stage+"_query"]
        assert len(score)==b-a
        return np.arange(a,b),score,receipt["bank"],receipt["parent"]
    raise FileNotFoundError((task,arm,stage))


def one(task):
    dst=ROOT/(task+".csv")
    root=Path("results/left_multisource_20261126_v1" if task in ("PSM","SWAT")
              else "results/left_smd_reliability_20261126_v1")/task
    bank={}
    meta=[]
    for mode in ("source","ordinary","replay"):
        p=root/"banks"/(mode+"_QUERY.npz")
        rec=read(p.with_suffix(".json"))
        assert digest(p)==rec["sha256"]
        endpoint = (root.parent if task.startswith("machine-") and mode=="source" else root)/mode
        training = read(endpoint/"receipt.json")
        assert digest(endpoint/"selected.pt")==training["sha256"]==rec["checkpoint_sha256"]
        assert not training.get("labels_read",False)
        with np.load(p) as data:
            ix,s,available=[data[k] for k in ("index","score","available")]
        assert np.array_equal(ix,np.arange(rec["start"],rec["stop"]))
        assert (available>=ix).all()
        bank["LEFT "+mode]=(ix,s,rec["sha256"],rec["checkpoint_sha256"])
        meta.append(dict(task=task,method="LEFT "+mode,bank=rec["sha256"],
                         start=int(ix[0]),stop=int(ix[-1])+1,delay_min=int((available-ix).min()),
                         delay_max=int((available-ix).max()),immediate_points=int((available==ix).sum()),
                         source_domains="TEP+SMD28" if task in ("PSM","SWAT") else "TEP+HAI",
                         model_width=25 if task=="PSM" else 31 if task=="SWAT" else 38,
                         scale="target normal prefix" if task in ("PSM","SWAT") else "target normal FIT",
                         training_receipt=str(endpoint/"receipt.json"),checkpoint=rec["checkpoint_sha256"],
                         source_steps=4000,target_steps=0 if mode=="source" else 2000,
                         target_exposure=training.get("target_exposure",0),
                         source_exposure=training.get("source_exposure",0)))
    for arm in ("A","C"):
        for mode in ("Z","U","S"):
            bank[arm+" "+mode]=original(task,arm,mode)
    low=max(Target(task).panels["query"][0],max(int(v[0][0]) for v in bank.values()))
    high=min(Target(task).panels["query"][1],min(int(v[0][-1])+1 for v in bank.values()))
    assert low<high
    pd.DataFrame(meta).to_csv(ROOT/(task+"_identity.csv"),index=False)
    if dst.exists():
        previous=pd.read_csv(dst)
        assert set(previous.method)==set(bank)
        for row in previous.itertuples():
            assert (row.start,row.stop,row.bank,row.checkpoint)==(low,high,*bank[row.method][2:])
        return
    y=labels(task)
    rows=[]
    for name,(ix,s,sha,parent) in bank.items():
        rows.append(dict(task=task,domain=task if task in ("PSM","SWAT") else "SMD",
                         method=name,seed=2025,start=low,stop=high,bank=sha,checkpoint=parent,
                         **subset_metrics(ix,s,y,low,high)))
    pd.DataFrame(rows).to_csv(dst,index=False)
    print(task,low,high,flush=True)


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(one,tasks()))
    pd.concat([pd.read_csv(ROOT/(t+".csv")) for t in tasks()]).to_csv(ROOT/"entity.csv",index=False)
    pd.concat([pd.read_csv(ROOT/(t+"_identity.csv")) for t in tasks()]).to_csv(ROOT/"identity.csv",index=False)
