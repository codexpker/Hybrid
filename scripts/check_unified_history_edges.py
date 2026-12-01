"""Independent CPU reference for the past-selected, ordered cross-coordinate RMS."""
import json
import math

import numpy as np
import torch

from hybrid_tsad.unified_lag import LAGS, lag_features


def reference(history,current,slope):
    t=np.concatenate([history,current])
    values=t.copy()
    values[1:]+=slope*np.diff(t,axis=0)
    H=len(history)
    cross=~np.eye(t.shape[1],dtype=bool)
    out=[]
    edges=[]
    for lag in LAGS:
        correlations=[]
        for e in (H-96,H-64,H-32,H,len(t)):
            a=values[e-16:e].copy()
            b=values[e-16-lag:e-lag].copy()
            a-=a.mean(axis=0)
            b-=b.mean(axis=0)
            correlations.append((a.T@b)/np.sqrt(np.outer((a*a).sum(0)+.001,(b*b).sum(0)+.001)))
        past=np.stack(correlations[:-1])
        ref=past.mean(0)
        quality=(np.abs(ref)-past.std(0,ddof=0))[cross]
        k=math.ceil(.1*len(quality))
        ix=np.argsort(quality)[-k:]
        edges.append(ix)
        error=(correlations[-1]-ref)**2
        self_sorted=np.sort(error.diagonal())
        out.extend([np.sqrt(self_sorted[-math.ceil(len(self_sorted)/10):].mean()+1e-8),
                    np.sqrt(error[cross][ix].mean()+1e-8)])
    return np.array(out),edges


def check():
    gen=np.random.default_rng(2025)
    result=[]
    for H,C in ((256,52),(512,79),(512,25),(512,31),(512,38)):
        h=gen.normal(size=(H,C));x=gen.normal(size=(100,C));s=gen.uniform(-.25,.25,C)
        expected,edges=reference(h,x,s)
        _,repeat=reference(h,-x[::-1],s)
        assert all(np.array_equal(a,b) for a,b in zip(edges,repeat,strict=True))
        Ht,Xt,St=map(torch.from_numpy,(h[None],x[None],s))
        got=lag_features(Ht,Xt,St,history_edges=True)
        old=lag_features(Ht,Xt,St)
        torch.testing.assert_close(old[::2],got[::2],rtol=0,atol=0)
        err=float(np.max(abs(got.numpy()-expected)))
        assert err<1e-10
        result.append(dict(history=H,channels=C,ordered_edges=len(edges[0]),
                           independent_reference_error=err,self_unchanged=True,edges_invariant_to_current=True))
    return result


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
