"""Existing exposed full-record mechanism banks; identities enter diagnostics only."""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .data import ROOT,write,digest
from .engine import load,model_path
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
        system.append(torch.stack(s).mean(0).cpu().numpy())
        local.append(torch.stack(l).mean(0).cpu().numpy())
    return np.concatenate(system),np.concatenate(local)

def run(seed,arm,stage="Z",task=None):
    dst=ROOT/"mechanisms"/str(seed)/arm/(stage if task is None else stage+"_"+task)
    if (dst/"receipt.json").exists():return
    path=(model_path(seed,arm)/"selected.pt" if stage=="Z" else
          model_path(seed,arm,stage,None if stage=="S" else task)/"final.pt")
    m,_=load(path);m.eval();rows=[];scores={}
    for bank,first,platform_seed in (("archived_exposed",680001,721031),("resampled_same_assumptions_exposed",848021,948031)):
        for lag in (4,8,16):
            for noise in (.04,.4):
                result={}
                for edit in ("clean","propagated","delay","weak"):
                    records=[generate(first+i,lag,noise,edit) for i in range(96)]
                    x=torch.as_tensor(np.stack([a[0] for a in records]),device="cuda")
                    ids=np.asarray([a[2] for a in records])
                    sys,loc=evidence(m,x)
                    result[edit]=(sys,loc[np.arange(len(x)),ids])
                    scores[f"{bank}_{lag}_{noise}_{edit}_system"]=sys
                    scores[f"{bank}_{lag}_{noise}_{edit}_variables"]=loc
                for pos,neg in (("delay","propagated"),("weak","clean"),("propagated","clean")):
                    for j,unit in enumerate(("system","known_receiver_diagnostic")):
                        a,b=result[pos][j],result[neg][j]
                        rows.append(dict(bank=bank,lag=lag,noise=noise,comparison=pos+"-"+neg,unit=unit,
                            count=len(a),AUC=roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],np.r_[a,b]),
                            paired_mean=float((a-b).mean()),paired_median=float(np.median(a-b)),
                            win=float(np.mean(a>b)),endpoint=191))
        bank_data,ids=regime(platform_seed,96)
        result={}
        for edit,x in bank_data.items():
            sy,lo=evidence(m,x)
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
    write(dst/"receipt.json",dict(seed=seed,arm=arm,stage=stage,task=task,checkpoint=digest(path),
         scores=digest(dst/"scores.npz"),footprint=192,endpoint=191,
         earlier_endpoint120="NA: insufficient W192 input; old results archived",
         development_exposure=True,known_identity_used_in_deployment=False))
