"""Pinned author-model adapters using legal normal FIT/SELECT and sealed score banks."""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import Target, digest, gather, tasks, write
from .engine import configure

ROOT = Path("results/lag_masked_range_paper_v1/external")
UPSTREAMS = {
    "AnomalyTransformer": ("repos/Anomaly-Transformer_20261028_v1", "b0ee470c8012bff857fb600462aec6209c4a18d9"),
    "TranAD": ("tmp/paper_upstreams/TranAD", "7ffb98d0c18189cc3d9ab732b4cb0278200a0af0"),
    "GDN": ("tmp/paper_upstreams/GDN", "9853899da860682669a134e4af315d036aab4eca"),
}


def kl(p,q):
    return (p * ((p+1e-4).log()-(q+1e-4).log())).sum(-1).mean(1)


def association(model,x,training):
    output, series, prior, _ = model(x)
    prior = [p/p.sum(-1,keepdim=True) for p in prior]
    series_loss = sum(kl(s,p.detach())+kl(p.detach(),s) for s,p in zip(series,prior,strict=True))
    prior_loss = sum(kl(p,s.detach())+kl(s.detach(),p) for s,p in zip(series,prior,strict=True))
    residual = (output-x).square().mean(-1)
    if training:
        return (residual.mean()-3*series_loss.mean()/len(prior),
                residual.mean()+3*prior_loss.mean()/len(prior))
    # This is the native per-window energy before thresholding or point adjustment.
    asym = sum(kl(s,p) + kl(p,s) for s,p in zip(series,prior,strict=True))
    return residual*torch.softmax(-50*asym,dim=-1)


def author_model(method,channels):
    folder, revision = UPSTREAMS[method]
    folder = Path(folder).resolve()
    assert subprocess.check_output(["git","-C",str(folder),"rev-parse","HEAD"],text=True).strip()==revision
    sys.path.insert(0,str(folder))
    if method == "AnomalyTransformer":
        from model.AnomalyTransformer import AnomalyTransformer
        return AnomalyTransformer(win_size=100,enc_in=channels,c_out=channels,e_layers=3)
    if method == "TranAD":
        # Execute just the pinned author's class. Optional DGL classes and CLI flags
        # in the same file are unrelated to this model and are not loaded.
        import ast
        import math
        from torch import nn
        from torch.nn import TransformerEncoder, TransformerDecoder
        from src.dlutils import PositionalEncoding
        from src.dlutils import TransformerEncoderLayer as OriginalEncoder
        from src.dlutils import TransformerDecoderLayer as OriginalDecoder

        class TransformerEncoderLayer(OriginalEncoder):
            def forward(self, *args, is_causal=False, **kwargs):
                if is_causal:
                    raise ValueError("The pinned encoder uses unmasked attention")
                return super().forward(*args, **kwargs)

        class TransformerDecoderLayer(OriginalDecoder):
            def forward(self, *args, tgt_is_causal=False, memory_is_causal=False, **kwargs):
                if tgt_is_causal or memory_is_causal:
                    raise ValueError("The pinned decoder uses unmasked attention")
                return super().forward(*args, **kwargs)

        namespace = locals() | {"lr":1e-4, "torch": torch}
        module = ast.parse((folder/"src/models.py").read_text())
        model_class = next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name=="TranAD")
        exec(compile(ast.Module(body=[model_class],type_ignores=[]),str(folder/"src/models.py"),"exec"),namespace)
        return namespace["TranAD"](channels).double()
    sys.path.insert(0, str(Path("tmp/paper_upstreams/deps").resolve()))
    from util.env import set_device
    from models.GDN import GDN
    from models import graph_layer
    from torch_geometric.utils import softmax as pyg_softmax
    # PyG 2.x reserves its third positional argument for a CSR pointer.
    graph_layer.softmax = lambda src, index, size: pyg_softmax(src, index, num_nodes=size)
    set_device("cuda")
    nodes = torch.arange(channels)
    pair = torch.cartesian_prod(nodes,nodes).T.contiguous()
    model = GDN([pair],channels,dim=64,input_dim=15,topk=min(20, channels-1))
    # The author layer returns [edge, head, feature] messages; node axis is 0.
    for layer in model.modules():
        if isinstance(layer, graph_layer.GraphLayer):
            layer.node_dim = 0
    model.register_buffer("registered_edges",pair)
    return model


def get_batch(x,ends,width,method):
    if method=="AnomalyTransformer":
        return torch.as_tensor(np.array(x[ends[:,None]+np.arange(1-width,1)]),device="cuda")
    batch = torch.as_tensor(np.array(x[ends[:,None]+np.arange(-width,1)]),device="cuda")
    return batch[:,:-1],batch[:,-1]


def evaluate(model,method,z,epoch,training):
    if method=="AnomalyTransformer":
        return association(model,z,training)
    x,y=z
    if method=="TranAD":
        # Retain the official shift: at t, its retrospective score is for t-1.
        x=x.double().transpose(0,1)
        reference=x[-1:]
        a,b=model(x,reference)
        first,second=(a-reference).square(),(b-reference).square()
        return ((first+(epoch-1)*second)/epoch).mean() if training else second.mean(-1)[0]
    out=model(x.transpose(1,2).contiguous(),model.registered_edges)
    return F.mse_loss(out,y) if training else (out-y).abs()


def run(task,method):
    dst=ROOT/method/task
    if (dst/"receipt.json").is_file():
        return
    dst.mkdir(parents=True,exist_ok=True)
    configure(2025)
    target=Target(task)
    fit,select=target.normal()
    width={"AnomalyTransformer":100,"TranAD":10,"GDN":15}[method]
    epochs={"AnomalyTransformer":3 if task=="PSM" else 10,"TranAD":5,"GDN":20}[method]
    # The TranAD sigmoid expects min-max inputs. FIT alone sets this additional scale.
    transform=lambda x:x
    if method=="TranAD":
        lo=fit.min(0); span=np.maximum(fit.max(0)-lo,1e-6)
        transform=lambda x:(x-lo)/span
        fit,select=transform(fit),transform(select)
        np.savez(dst/"fit_scale.npz",lo=lo,span=span)
    model=author_model(method,fit.shape[1]).cuda()
    lr=.008 if method=="TranAD" and task=="SWAT" else .001 if method=="GDN" else .0001
    opt=(torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-5) if method=="TranAD"
         else torch.optim.Adam(model.parameters(),lr=lr))
    scheduler=torch.optim.lr_scheduler.StepLR(opt,5,.9) if method=="TranAD" else None
    rng=np.random.default_rng(2025)
    rows=np.linspace(width,len(select)-1,min(1024,len(select)-width),dtype="int64")
    mini=64 if method=="AnomalyTransformer" else 128
    best=np.inf
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        # Author objectives, fixed exposure cap per epoch across devices.
        ends=rng.integers(width,len(fit),size=4096)
        for group in np.array_split(ends,max(1,len(ends)//mini)):
            opt.zero_grad(set_to_none=True)
            loss=evaluate(model,method,get_batch(fit,group,width,method),epoch,True)
            loss=(sum(loss) if isinstance(loss,tuple) else loss)
            if not torch.isfinite(loss):
                raise ValueError((task,method,"nonfinite training loss"))
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            select_values=[]
            for group in np.array_split(rows,max(1,int(np.ceil(len(rows)/mini)))):
                val=evaluate(model,method,get_batch(select,group,width,method),epoch,True)
                select_values.append([float(v) for v in val] if isinstance(val,tuple) else [float(val)])
        risk=np.mean(select_values,axis=0)
        # AT uses both author objectives and accepts only simultaneous improvement.
        if np.all(risk < best):
            best=risk
            torch.save(model.state_dict(),dst/"selected.pt")
        history.append(dict(epoch=epoch,select=risk.tolist()))
        write(dst/"history.json",history)
        if scheduler:
            scheduler.step()
        if method=="AnomalyTransformer":
            opt.param_groups[0]["lr"]=lr*0.5**(epoch-1)
        print(method,task,history[-1],flush=True)
    model.load_state_dict(torch.load(dst/"selected.pt",weights_only=True))
    model.eval()
    public=target.panels["public"]
    offset=target.origin
    with torch.inference_mode():
        if method=="AnomalyTransformer":
            ends=np.arange(width-1,len(target.x),width)
            vectors=[evaluate(model,method,get_batch(target.x,g,width,method),epochs,False).flatten().cpu().numpy()
                     for g in np.array_split(ends,max(1,int(np.ceil(len(ends)/mini))))]
            score=np.concatenate(vectors)
            index=offset+np.arange(len(score))
            available=offset+np.repeat(ends,width)
        else:
            a=max(width,public[0]-offset+(1 if method=="TranAD" else 0)-3)
            ends=np.arange(a,min(len(target.x),public[1]-offset+(1 if method=="TranAD" else 0)))
            score=np.concatenate([evaluate(model,method,get_batch(transform(np.asarray(
                target.x[g[0]-width:g[-1]+1])),g-g[0]+width,width,method),epochs,False).cpu().numpy()
                for g in np.array_split(ends,max(1,int(np.ceil(len(ends)/512))))])
            index=offset+ends-(1 if method=="TranAD" else 0)
            available=index.copy()
            if method=="GDN":
                val=np.concatenate([evaluate(model,method,get_batch(select,g,width,method),epochs,False).cpu().numpy()
                                    for g in np.array_split(rows,8)])
                q=np.quantile(val,[.25,.5,.75],axis=0)
                score=(score-q[1])/(abs(q[2]-q[0])+1e-2)
                score=np.lib.stride_tricks.sliding_window_view(score,4,axis=0).mean(-1).max(-1)
                index,available=index[3:],available[3:]
    assert len(score)==len(index)==len(available) and np.isfinite(score).all()
    np.savez_compressed(dst/"scores.npz",index=index,score=score,available=available)
    write(dst/"receipt.json",dict(method=method,task=task,seed=2025,upstream=UPSTREAMS[method][1],
        labels_read=False,scaler="archived target-normal scaler; TranAD additionally min-max on FIT",
        checkpoint=digest(dst/"selected.pt"),bank=digest(dst/"scores.npz"),width=width,
        epochs=epochs,epoch_windows=4096,public=public,stopped_at=history[-1]["epoch"],
        numeric=target.identity["numeric"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=tuple(UPSTREAMS))
    parser.add_argument("task",nargs="?")
    args=parser.parse_args()
    for task in (args.task,) if args.task else tasks():
        try:
            run(task,args.method)
        except Exception as error:
            write(ROOT/"errors"/f"{args.method}_{task}.json",dict(error=repr(error)))
            print(task,repr(error),file=sys.stderr,flush=True)
