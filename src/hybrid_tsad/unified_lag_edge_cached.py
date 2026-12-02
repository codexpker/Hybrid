"""Replace only cross coordinates of archived unchanged-weight target features."""
import math
from pathlib import Path
import time

import numpy as np
import torch

from .native_v_conditioning import sha
from .timeradar_history_deviation_eval import load
from .timeradar_history_paper import read
from .timeradar_history_smd import array_hash
from .trajectory_experiment import dump
from .unified_lag import LAGS, lag_features
from .unified_lag_features import restore, target_windows, extract


def history_features(net,h, *, memory=False):
    enc=net.history
    y=h.transpose(1,2)
    batch,channels,length=y.shape
    patches=y.unfold(-1,32,32)
    count=patches.shape[-2]
    t=torch.arange(count,dtype=h.dtype,device=h.device)
    freq=torch.exp(torch.arange(0,enc.width,2,device=h.device,dtype=h.dtype)*(-math.log(10000)/enc.width))
    angle=t[:,None]*freq
    pos=torch.stack((angle.sin(),angle.cos()),-1).flatten(-2)
    ends=torch.arange(31,length,32,device=h.device)
    mean=y.cumsum(-1)[...,ends]/(ends+1)
    var=(y.square().cumsum(-1)[...,ends]/(ends+1)-mean.square()).clamp_min(0)
    base=enc.patch(patches)+pos+enc.statistics(torch.stack((mean,(var+1e-6).sqrt()),-1))
    memories=[]
    own=[]
    for scale in enc.scales:
        k=count//scale
        a=base.reshape(batch*channels,k,scale,enc.width).mean(2)
        mask=torch.ones(k,k,dtype=torch.bool,device=h.device).triu(1)
        a=enc.temporal(a,mask=mask).reshape(batch,channels,k,enc.width)
        v=a.transpose(1,2).reshape(batch*k,channels,enc.width)
        a=enc.norm(v+enc.variable(v,v,v,need_weights=False)[0])
        tokens=a.reshape(batch,k,channels,enc.width)
        own.append(tokens[:,-1])
        if memory:
            memories.append(tokens.transpose(1,2))
    return (torch.cat(memories,2).flatten(1,2) if memory else None), torch.stack(own).mean(0)

def history_slopes(net,h):
    return .25*net.filter_slope(history_features(net,h)[1]).squeeze(-1).tanh()


def cross_features(samples,slopes):
    seq=samples[:,1:]+slopes[:,None]*(samples[:,1:]-samples[:,:-1])
    last=seq.shape[1]
    ends=torch.tensor([last-196,last-164,last-132,last-100,last],device=seq.device)
    ix=ends[:,None]+torch.arange(-16,0,device=seq.device)
    def vectors(idx):
        s=seq[:,idx]
        s=s-s.mean(2,keepdim=True)
        return s*(s.square().sum(2,keepdim=True)+.001).rsqrt()
    now=vectors(ix)
    mask=~torch.eye(seq.shape[-1],device=seq.device,dtype=torch.bool)
    cols=[]
    for lag in LAGS:
        matrix=now.transpose(2,3)@vectors(ix-lag)
        past=matrix[:,:4]
        ref=past.mean(1)
        quality=(ref.abs()-past.std(1,correction=0))[:,mask]
        chosen=quality.topk(math.ceil(.1*quality.shape[-1])).indices
        error=(matrix[:,-1]-ref).square()[:,mask]
        cols.append((error.gather(1,chosen).mean(-1)+1e-8).sqrt())
    return torch.stack(cols,-1)


@torch.no_grad()
def run(w,out,old,arm,d):
    if d=="scale":
        return extract(w,out,"initial","scale",0,1)
    tick=time.monotonic()
    prior="unified" if arm=="fixed" else "initial"
    keys,base=load(old,prior,d)
    x,origin,ix,_,_=target_windows(w,d,prior)
    np.testing.assert_array_equal(ix,keys)
    input_hash=array_hash(x)
    for p in (old/"features"/prior/d).glob("*.json"):
        assert read(p)["input_id"]==input_hash and sha(p.with_suffix(".npz"))==read(p)["sha256"]
    net,parent=restore(w,old,prior)
    for p in (old/"features"/prior/d).glob("*.json"):
        assert read(p)["parent"]==parent
    data=torch.as_tensor(x,device="cuda")
    ix_gpu=torch.as_tensor(ix-origin,device="cuda")
    result=base.numpy().copy()
    offsets=torch.arange(-611,1,device="cuda")
    worst=0.
    for i in range(0,len(ix),32):
        samples=data[ix_gpu[i:i+32,None]+offsets]
        h=samples[:,:512]
        slope=(torch.zeros_like(h[:,0]) if arm=="initial" else history_slopes(net,h))
        values=cross_features(samples,slope)
        if i in (0,(len(ix)//64)*32,((len(ix)-1)//32)*32):
            s=.25*net.filter_slope(net.history(h[:1])[1]).squeeze(-1).tanh()
            torch.testing.assert_close(s,slope[0],rtol=2e-5,atol=2e-6)
            test=lag_features(h[:1],samples[:1,512:],s,history_edges=True)[1::2]
            worst=max(worst,float((test-values[0]).abs().max()))
            torch.testing.assert_close(test,values[0],rtol=2e-5,atol=2e-6)
        result[i:i+32,2::2]=values.cpu().numpy()
    dest=out/"features"/arm/d
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/"0.npz"
    np.savez_compressed(path,keys=ix,features=result)
    dump(path.with_suffix(".json"),dict(input_id=input_hash,parent=parent,points=len(ix),
         keys_sha256=array_hash(ix),sha256=sha(path),part=0,parts=1,seconds=time.monotonic()-tick,
         peak_bytes=torch.cuda.max_memory_allocated(),standalone_max_error=worst,
         reused_columns=[0,1,3,5],cross_selection="past_strength_stability"))


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    run(*(Path(s).resolve() for s in sys.argv[1:4]),*sys.argv[4:])
