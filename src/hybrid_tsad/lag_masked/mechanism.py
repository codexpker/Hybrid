"""Existing exposed full-record mechanism banks; identities enter diagnostics only."""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .data import ROOT,write,digest
from .engine import load,model_path,run_root
from .model import evaluation_masks
from ..native_fraction.receiver_probe import generate
from ..native_fraction.operating_probe import regime

@torch.inference_mode()
def evidence(m,x,batch=16,**kwargs):
    system=[];local=[]
    for i in range(0,len(x),batch):
        a=x[i:i+batch];s=[];l=[]
        for mask in evaluation_masks(a.shape[-1],a.device):
            y=m(a,mask[None].expand(len(a),-1,-1),loss=False,**kwargs)
            s.append(y["score"])
            l.append(y["local"][:,:,-1,-1])
        ss=torch.stack(s).mean(0)
        ll=torch.stack(l).mean(0)
        torch.testing.assert_close(ss,ll.mean(-1),atol=2e-6,rtol=2e-6)
        system.append(ss.cpu().numpy())
        local.append(ll.cpu().numpy())
    return np.concatenate(system),np.concatenate(local)

MECHANISM_BANKS = (
    ("archived_exposed",680001,721031,192),
    ("resampled_same_assumptions_exposed",848021,948031,192),
    ("fixed_same_process_warmup_discarded",2026120500,2026121500,384),
)


def run(seed,arm,stage="Z",task=None,intervention=None,update_rule="all",*,checkpoint=None,output=None,
        observer=None,banks=MECHANISM_BANKS):
    intervention=intervention or {}
    name=(stage if task is None else stage+"_"+task)
    if intervention:name+="_"+next(iter(intervention))
    dst=output if output is not None else run_root(update_rule)/"mechanisms"/str(seed)/arm/name
    if (dst/"receipt.json").exists():return
    path=checkpoint
    if path is None:
        path=(model_path(seed,arm)/"selected.pt" if stage=="Z" else
              model_path(seed,arm,stage,None if stage=="S" else task,update_rule)/"final.pt")
    m,_=load(path);m.eval();rows=[];scores={}
    for bank,first,platform_seed,generated_length in banks:

        for lag in (4,8,16):
            for noise in (.04,.4):
                result={}
                for edit in ("clean","propagated","delay","weak"):
                    records=[generate(first+i,lag,noise,edit,n=generated_length) for i in range(96)]
                    x=torch.as_tensor(np.stack([a[0][-192:] for a in records]),device="cuda")
                    ids=np.asarray([a[2] for a in records])
                    if observer is None:
                        sys,loc=evidence(m,x,**intervention)
                    else:
                        senders=np.asarray([a[1] for a in records])
                        sys,loc=observer(m,x,senders,ids,bank,lag,noise,edit)
                    result[edit]=(sys,loc[np.arange(len(x)),ids])
                    scores[f"{bank}_{lag}_{noise}_{edit}_system"]=sys
                    scores[f"{bank}_{lag}_{noise}_{edit}_variables"]=loc
                for pos,neg in (("delay","propagated"),("weak","clean"),("propagated","clean")):
                    for j,unit in enumerate(("system","known_receiver_diagnostic")):
                        a,b=result[pos][j],result[neg][j]
                        rows.append(dict(bank=bank,lag=lag,noise=noise,comparison=pos+"-"+neg,unit=unit,
                            count=len(a),AUC=roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],np.r_[a,b]),
                            paired_mean=float((a-b).mean()),paired_median=float(np.median(a-b)),
                            win=float(np.mean(a>b)),endpoint=generated_length-1,window_start=generated_length-192))
        platform=regime(platform_seed,96,identities=observer is not None)
        bank_data,ids=platform[:2]
        if observer is not None:
            senders=platform[2].eq(0).long().argmax(-1).cpu().numpy()
        result={}
        for edit,x in bank_data.items():
            if observer is None:
                sy,lo=evidence(m,x,**intervention)
            else:
                sy,lo=observer(m,x,senders,ids.cpu().numpy(),bank,8,.1,edit)
            result[edit]=(sy,lo[np.arange(len(x)),ids.cpu().numpy()])
            scores[f"{bank}_platform_{edit}_system"]=sy
            scores[f"{bank}_platform_{edit}_variables"]=lo
        for pos,neg in (("violation","propagated"),("propagated","clean")):
            for j,unit in enumerate(("system","known_receiver_diagnostic")):
                a,b=result[pos][j],result[neg][j]
                rows.append(dict(bank=bank,lag=8,noise=.1,comparison=pos+"-"+neg,unit=unit,
                    count=len(a),AUC=roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],np.r_[a,b]),
                    paired_mean=float((a-b).mean()),paired_median=float(np.median(a-b)),
                    win=float(np.mean(a>b)),endpoint=191))
    dst.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(dst/"metrics.csv",index=False);np.savez_compressed(dst/"scores.npz",**scores)
    write(dst/"receipt.json",dict(seed=seed,arm=arm,stage=stage,task=task,intervention=intervention,checkpoint=digest(path),
         scores=digest(dst/"scores.npz"),footprint=192,endpoint=191,
         earlier_endpoint120="NA: insufficient W192 input; old results archived",
         development_exposure=True,known_identity_used_in_deployment=False,
         **(observer.seal(dst) if observer is not None else {})))
