"""Versioned W192 schedules over existing lawful records; no label imports."""
import hashlib,json,os
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from .model import W
from ..native_fraction.train import normal_groups
from ..native_fraction.target_response_run import normal_data

ROOT=Path("results/lag_masked_v1")
INPUT=Path("results/native_fraction_v1/inputs")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    os.replace(tmp,path)

def tasks():
    return ["PSM","SWAT"]+sorted(p.name for p in INPUT.glob("machine-*") if (p/"identity.json").exists())

def gather(x,ends,device="cuda"):
    ends=np.asarray(ends,dtype="int64")
    if ends.min()<W-1 or ends.max()>=len(x):
        raise ValueError(("Illegal W192 footprint",ends.min(),ends.max(),len(x)))
    return torch.as_tensor(np.asarray(x[ends[:,None]+np.arange(-W+1,1)]).astype("float32"),device=device)

@lru_cache(maxsize=1)
def source_records():
    # Reuse immutable preprocessed observations, NEVER trainable features.
    groups=normal_groups("source")
    for domains in groups.values():
        for records in domains:
            for record in records:record.flags.writeable=False
    return groups

class Source:
    def __init__(self):
        self.groups=source_records()
    def schedule(self,seed,phase,steps,count):
        path=ROOT/"plans"/f"{seed}_{phase}_{steps}_{count}.npz"
        if not path.exists():
            rng=np.random.default_rng(seed+{"warm":11000,"extend":22000,"adapt":33000}[phase])
            arr={}
            for domain,records in enumerate(self.groups["fit"]):
                ids=rng.integers(len(records),size=(steps,count))
                ends=np.empty_like(ids)
                for j,r in enumerate(records):
                    at=ids==j
                    ends[at]=rng.integers(W-1,len(r),size=int(at.sum()))
                arr[f"id{domain}"]=ids;arr[f"end{domain}"]=ends
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_name(path.name+f".{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp,**arr)
            # Concurrent cold workers must never observe a partly written schedule.
            # np.savez arrays/ZIP metadata are deterministic for this fixed stream.
            os.replace(tmp,path)
        return dict(np.load(path)),digest(path)
    def panel(self,role,domain,count=256):
        records=self.groups[role][domain]
        # Deterministic strata spanning every original record; no teacher qualification.
        pieces=[]
        for j,x in enumerate(records):
            n=max(1,count//len(records))
            ends=np.linspace(W-1,len(x)-1,n).astype("int64")
            pieces.extend((j,int(e)) for e in ends)
        return pieces
    def windows(self,domain,ids,ends,role="fit"):
        records=self.groups[role][domain]
        return np.stack([records[int(i)][int(e)-W+1:int(e)+1] for i,e in zip(ids,ends)]).astype("float32")

class Target:
    def __init__(self,task):
        self.task=task;self.root=INPUT/task
        self.identity=json.loads((self.root/"identity.json").read_text())
        assert digest(self.root/"numeric.npy")==self.identity["numeric"]
        assert digest(self.root/"plan.npz")==self.identity["plan"]
        self.x=np.load(self.root/"numeric.npy",mmap_mode="r")
        self.plan=dict(np.load(self.root/"plan.npz"))
        self.origin=self.identity["origin"]
        for key,a in self.plan.items():
            if key=="weights":continue
            if a.min()-self.origin<W-1 or a.max()-self.origin>=len(self.x):
                raise ValueError((task,key,"W192 footprint unavailable"))
        self.panels={k:[max(a,self.origin+W-1),b] for k,(a,b) in self.identity["panels"].items()}
        self.f_qualification=None
        if self.identity["eligible"]:
            # The old copy loss reconstructed only the final100, with unlabeled past context.
            # MMA reconstructs ALL192: restrict copy endpoints inside the SAME annotated512 block.
            from ..timeradar_history_paper import FROZEN,PAPER
            support=Path(FROZEN if task in ("PSM","SWAT") else PAPER)/task/"F_support_full_normal_block"/"support.json"
            meta=json.loads(support.read_text())
            a,b=meta["normal_support"]
            normal_ends=np.arange(a+W-1,b,dtype="int64")
            self.f_qualification=dict(normal_support=[a,b],normal_label_points=b-a,
                  legal_W192_normal_ends=len(normal_ends),event_unchanged=True,
                  original_plan=self.identity["plan"],support_sha=digest(support))
            if not len(normal_ends):
                self.identity["eligible"]=False
                self.f_qualification["reason"]="No wholly labeled normal W192 reconstruction window"
            else:
                rng=np.random.default_rng(np.random.SeedSequence(2025).spawn(3)[0])
                self.plan["copy"]=rng.choice(normal_ends,size=(240,32))
                # Positive/negative scoring plans stay original. Their last16-point score reference
                # lies inside the annotated block/event; past context retains its unlabeled permission.
                for key,limits in (("negative",(a,b)),("positive",meta.get("abnormal_event",meta.get("abnormal_support")))):
                    z=self.plan[key]
                    assert z.min()-15>=limits[0] and z.max()<limits[1]
                path=ROOT/"plans"/("F_W192_"+task+".npz")
                if not path.exists():
                    path.parent.mkdir(parents=True,exist_ok=True)
                    tmp=path.with_name(path.name+f".{os.getpid()}.tmp.npz")
                    np.savez_compressed(tmp,**{k:self.plan[k] for k in ("copy","negative","positive","weights")})
                    os.replace(tmp,path)
                with np.load(path) as old:
                    assert all(np.array_equal(old[k],self.plan[k]) for k in ("copy","negative","positive","weights"))
                self.f_qualification["new_plan_sha"]=digest(path)
    def get(self,ends,device="cuda"):
        return gather(self.x,np.asarray(ends)-self.origin,device)
    def normal(self):
        fit,select=normal_data(self.task)
        return np.asarray(fit,dtype="float32"),np.asarray(select,dtype="float32")
