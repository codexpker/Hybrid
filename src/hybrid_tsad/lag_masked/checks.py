"""Necessary new-path witnesses on actual source/target batches, never model selection."""
import json,time,copy
import numpy as np
import torch
from .model import MaskedDetector,mask_pair,evaluation_masks,P,N
from .data import ROOT,Source,Target,write,tasks

def run():
    from .engine import configure
    configure(2025);source=Source()
    x=torch.as_tensor(source.windows(0,[0,1],[191,255]),device="cuda")
    base=MaskedDetector("base").cuda().eval()
    m=MaskedDetector("full").cuda().eval()
    m.load_state_dict(base.state_dict(),strict=False)
    mask=mask_pair(len(x),x.shape[-1],device="cuda")
    a=m(x,mask,details=True);b=base(x,mask)
    zero=float((a["reconstruction"]-b["reconstruction"]).abs().max())
    assert zero==0
    # Perturb precisely the hidden entries of ONE view, all variables, any magnitude.
    xp=x.transpose(1,2).unflatten(-1,(N,P)).clone()
    xp[mask]+=13.;xp=xp.flatten(-2).transpose(1,2)
    pred0,d0=m.view(x,mask,details=True)
    pred1,d1=m.view(xp,mask,details=True)
    isolation={k:float((d0[k].float()-d1[k].float()).abs().max())
               for k in ("alpha","attention","legal")}
    isolation["prediction"]=float((pred0-pred1).abs().max())
    assert max(isolation.values())==0
    perm=torch.randperm(x.shape[-1],device="cuda")
    p,dp=m.view(x[:,:,perm],mask[:,perm],details=True)
    equiv=float((p-pred0[:,perm]).abs().max());assert equiv<2e-5
    # Nonzero output exercises all layers for the actual future updated network.
    with torch.no_grad():m.read.output.weight.normal_(0,.01)
    p2,_=m.view(x,mask)
    p3,_=m.view(xp,mask)
    nonzero_isolation=float((p2-p3).abs().max());assert nonzero_isolation==0
    p4,_=m.view(x[:,:,perm],mask[:,perm])
    nonzero_equiv=float((p4-p2[:,perm]).abs().max());assert nonzero_equiv<3e-5
    invisible=torch.ones_like(mask)
    _,di=m.view(x,invisible,details=True)
    no_candidate=float(di["delta"].abs().max());assert no_candidate==0
    illegal=~m.read.inside
    allowed=di["legal"].reshape(len(x),N,4,x.shape[-1],x.shape[-1],7)
    # Check real masks, not merely the all-invisible case.
    _,di=m.view(x,mask,details=True)
    lg=di["legal"].reshape(len(x),N,4,x.shape[-1],x.shape[-1],7)
    assert not lg.permute(1,5,0,2,3,4)[illegal].any()
    # Exact FRFT endpoints against identity and normalized FFT.
    basis=m.read.basis
    re=(basis*torch.cos(-torch.pi/2*m.read.modes))@basis.T
    im=(basis*torch.sin(-torch.pi/2*m.read.modes))@basis.T
    frft0=float((basis@basis.T-torch.eye(16,device="cuda")).abs().max())
    frft1=float((torch.complex(re,im)-torch.fft.fft(torch.eye(16,device="cuda"),norm="ortho")).abs().max())
    assert max(frft0,frft1)<2e-5
    # Expected zero upstream gradient at Wo=0, then actual sequential updates.
    m=MaskedDetector("full").cuda().eval()
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    before={n:p.detach().clone() for n,p in m.named_parameters() if n.startswith("read.")}
    gradient=[]
    for step in range(3):
        opt.zero_grad();o=m(x,mask);o["loss"].backward()
        gradient.append({name:float(sum((p.grad.square().sum() for p in group if p.grad is not None),
                                           torch.tensor(0.,device="cuda")).sqrt())
                         for name,group in {
                             "output":list(m.read.output.parameters()),
                             "order":list(m.read.order.parameters()),
                             "key_value":list(m.read.key.parameters())+list(m.read.value.parameters())}.items()})
        opt.step()
    assert gradient[0]["output"]>0 and gradient[0]["order"]==0 and gradient[0]["key_value"]==0
    assert gradient[1]["order"]>0 and gradient[1]["key_value"]>0
    change={n:float((p-before[n]).abs().max()) for n,p in m.named_parameters() if n in before}
    assert all(v>0 for v in change.values())
    # Self control must exclude peers from BOTH order context and candidate read.
    self_model=MaskedDetector("self").cuda().eval()
    with torch.no_grad():self_model.read.output.weight.normal_(0,.01)
    xx=x[:,:,:5];mm=mask[:,:5]
    zz=xx.clone();zz[:,:,1:]+=10
    sa,sinfo=self_model.view(xx,mm,details=True)
    sb,sinfo2=self_model.view(zz,mm,details=True)
    self_error=float((sa[:,0]-sb[:,0]).abs().max())
    assert self_error==0
    # Batch inference must use exactly the same mask plans as B1.
    with torch.no_grad():
        batched=m.score(x)
        single=torch.cat([m.score(row[None]) for row in x])
        batch_error=float((batched-single).abs().max())
        assert torch.allclose(batched,single,atol=2e-5,rtol=2e-5)
    # Variable count is a tensor dimension, never a learned parameter axis.
    params=sum(p.numel() for p in m.parameters())
    for c in (1,3,7):
        o=m(torch.randn(2,192,c,device="cuda"))
        assert torch.isfinite(o["loss"])
        assert params==sum(p.numel() for p in m.parameters())
    throughput=[]
    for arm in ("base","full"):
        for domain in (0,1):
            z=torch.as_tensor(source.windows(domain,[0]*4,[191,207,223,239]),device="cuda")
            net=MaskedDetector(arm).cuda();optimizer=torch.optim.AdamW(net.parameters(),lr=1e-3)
            for _ in range(2):
                optimizer.zero_grad();net(z)["loss"].backward();optimizer.step()
            torch.cuda.synchronize();t=time.perf_counter()
            for _ in range(10):
                optimizer.zero_grad();net(z)["loss"].backward();optimizer.step()
            torch.cuda.synchronize();train=(time.perf_counter()-t)/10
            net.eval();torch.cuda.synchronize();t=time.perf_counter()
            with torch.inference_mode():
                for _ in range(5):net.score(z)
            torch.cuda.synchronize();score=(time.perf_counter()-t)/20
            throughput.append(dict(arm=arm,domain=("TEP","HAI")[domain],channels=z.shape[-1],
                                   micro=4,training_seconds=train,score_seconds_per_window=score))
    # Requalify each old numeric plan; do not load labels here.
    target_rows=[]
    for task in tasks():
        z=Target(task)
        target_rows.append(dict(task=task,channels=z.x.shape[-1],eligible=z.identity["eligible"],
                               panels=z.panels,minimum_U_start=int(z.plan["u"].min())-191,
                               input_sha=z.identity["numeric"],plan_sha=z.identity["plan"],support=z.f_qualification))
    out=dict(self_peer_exclusion_error=self_error,batch_score_error=batch_error,zero_branch_max_error=zero,hidden_intervention=isolation,updated_hidden_error=nonzero_isolation,
             permutation_error=equiv,updated_permutation_error=nonzero_equiv,
             no_candidate_read=no_candidate,frft_identity_error=frft0,frft_fourier_error=frft1,
             sequential_gradients=gradient,actual_branch_changes=change,
             parameters=dict(base=sum(p.numel() for p in base.parameters()),full=params),
             throughput=throughput,targets=target_rows,environment_rebuilt=False)
    write(ROOT/"checks.json",out);print(json.dumps(out),flush=True)
    return out
