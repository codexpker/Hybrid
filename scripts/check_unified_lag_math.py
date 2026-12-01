"""Independent CPU reference for signed time coordinates, diagonal and cross reductions."""
import json
import math

import torch
from hybrid_tsad.unified_lag import lag_features


def reference(h, x, slope):
    whole=torch.cat([h,x],dim=1)[0]
    seq=whole.clone()
    seq[1:]+=slope*(whole[1:]-whole[:-1])
    length=h.shape[1]
    values=[]
    for lag in (1,4,8):
        matrices=[]
        for end in [length-96,length-64,length-32,length,len(seq)]:
            a=seq[end-16:end].clone()
            b=seq[end-16-lag:end-lag].clone()
            a-=a.mean(0); b-=b.mean(0)
            denom=torch.outer(a.square().sum(0)+.001,b.square().sum(0)+.001).sqrt()
            matrices.append(a.T @ b / denom)
        error=(matrices[-1]-torch.stack(matrices[:4]).mean(0)).abs()
        others=~torch.eye(error.shape[0],dtype=torch.bool)
        for group in (error.diag(),error[others]):
            k=math.ceil(.1*group.numel())
            largest=group.sort(descending=True).values[:k]
            values.append((largest.square().mean()+1e-8).sqrt())
    return torch.stack(values)


if __name__=="__main__":
    torch.set_num_threads(1)
    rng=torch.Generator().manual_seed(2025)
    results=[]
    for n,c in [(256,52),(512,79),(512,25),(512,31),(512,38)]:
        h=torch.randn((1,n,c),generator=rng)
        x=torch.randn((1,100,c),generator=rng)
        slope=torch.rand(c,generator=rng)*.5-.25
        h[:,:,1]=1
        x[:,:,1]=1
        raw=lag_features(h,x,slope)
        expected=reference(h,x,slope)
        torch.testing.assert_close(raw,expected,rtol=2e-5,atol=2e-6)
        permutation=torch.randperm(c,generator=rng)
        other=lag_features(h[:,:,permutation],x[:,:,permutation],slope[permutation])
        torch.testing.assert_close(raw,other,rtol=2e-5,atol=2e-6)
        results.append(dict(history=n,channels=c,direct_max_error=float((raw-expected).abs().max()),
                            permutation_max_error=float((raw-other).abs().max())))
    print(json.dumps(results,indent=2))
