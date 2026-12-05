"""Small selected-endpoint functional witnesses; no target labels or tuning."""
import json
import torch
from .data import ROOT,Source,write,digest
from .engine import load,model_path,fit_scale
from .model import mask_pair

@torch.no_grad()
def run(seed,arm):
    dst=model_path(seed,arm)
    if (dst/"selected_check.json").exists():return
    m,z=load(dst/"selected.pt");m.eval()
    init,_=load(dst/"initial.pt");init.eval()
    parent,_=load(model_path(seed,"base","warm")/"selected.pt");parent.eval()
    curve=json.loads((dst/"curve.json").read_text())
    expected=min(curve,key=lambda r:(r["select"],r["step"]))["step"]
    assert expected==z["step"]
    src=Source();rows=[]
    for d in (0,1):
        x=torch.as_tensor(src.windows(d,[0,0],[191,255]),device="cuda")
        g=torch.Generator(device="cuda").manual_seed(501000+d)
        mask=mask_pair(len(x),x.shape[-1],g,device="cuda")
        ia=init(x,mask);pa=parent(x,mask)
        initial_error=float((ia["reconstruction"]-pa["reconstruction"]).abs().max())
        assert initial_error==0
        changed=x.transpose(1,2).unflatten(-1,(12,16)).clone()
        changed[mask]+=17;changed=changed.flatten(-2).transpose(1,2)
        a,aa=m.view(x,mask,details=True);b,bb=m.view(changed,mask,details=True)
        isolation=float((a-b).abs().max());assert isolation==0
        if m.read is not None:
            assert (aa["alpha"]-bb["alpha"]).abs().max()==0
            assert (aa["attention"]-bb["attention"]).abs().max()==0
            alpha_mean=float(aa["alpha"].mean())
            alpha_min=float(aa["alpha"].min());alpha_max=float(aa["alpha"].max())
            read_norm=float(aa["delta"].square().mean().sqrt())
        else:alpha_mean=alpha_min=alpha_max=read_norm=None
        score=m.score(x)
        solo=torch.cat([m.score(y[None]) for y in x])
        batch_error=float((score-solo).abs().max())
        torch.testing.assert_close(score,solo,atol=2e-5,rtol=2e-5)
        rows.append(dict(domain=("TEP","HAI")[d],initial_base_error=initial_error,
              selected_hidden_error=isolation,batch_error=batch_error,
              alpha_mean=alpha_mean,alpha_min=alpha_min,alpha_max=alpha_max,read_rms=read_norm))
    groups={}
    for n,p in m.named_parameters():
        name=("read."+n.split(".")[1]) if n.startswith("read.") else n.split(".")[0]
        delta=(p-init.state_dict()[n]).square().sum()
        groups[name]=groups.get(name,0.)+float(delta)
    groups={k:v**.5 for k,v in groups.items()}
    scale=fit_scale(seed,arm,m,src) if arm in ("base","full") else None
    write(dst/"selected_check.json",dict(seed=seed,arm=arm,selected=z["step"],selected_sha=digest(dst/"selected.pt"),
          source_rows=rows,parameter_displacement_l2=groups,rank_scale=scale,
          selected_by="fixed balanced normal SOURCE SELECT objective",target_labels_read=False))
