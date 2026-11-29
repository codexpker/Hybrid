"""Prespecified matched-window diagnostics for archived and decoder-rank F."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from .left_multisource import target_inputs
from .native_v_conditioning import WEIGHT_SHA, sha
from .timeradar_history_context import record_window
from .timeradar_history_experiment import model
from .timeradar_history_f import ranking_loss
from .timeradar_history_paper import DEV, F_ARMS, PAPER, REVISED_F, f_checkpoint, read
from .timeradar_history_paper_metrics import queries
from .trajectory_evaluation import save_rows
from .trajectory_experiment import ROLES, dump, target


CONTROL = Path("results/controlled_complementarity_20261121_v2")
GROUPS = ("history", "interaction", "decoder")
MEASURES = ("E_full", "V_full", "E_end", "V_end", "copy_MSE", "injection_ratio")


def uniform(ends, n):
    values = ends[np.linspace(0, len(ends)-1, min(len(ends), n), dtype=int)]
    assert len(values)==len(np.unique(values))
    return values.tolist()


def plan(w,out):
    spec = {}
    prior = w/PAPER
    for d in ("PSM","SWAT"):
        folder=prior/d/"F_support_full_normal_block"
        meta=read(folder/"support.json")
        with np.load(folder/"inputs.npz") as bank:
            normal=bank["normal_ends"]
            anomalous=np.setdiff1d(bank["ends"],normal)
        probes={}
        with (prior/f"controlled_{d}.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["arm"]=="native" and row["qualified"]=="True":
                    key=(int(row["block"]),row["lag"],row["bank_sha256"])
                    probes.setdefault(key,[]).append(int(row["offset"]))
        lo,hi=ROLES[d]["SELECT"]
        spec[d]=dict(support_normal=uniform(normal,32),support_anomaly=uniform(anomalous,32),
            normal_select=uniform(np.arange(lo+611,hi),16),gradient_plan_step=0,
            support_inputs_sha256=meta["inputs_sha256"],support_plan_sha256=meta["plan_sha256"],
            probes=[dict(block=b,lag=lag,sha256=digest,offsets=uniform(np.array(offsets),5))
                    for (b,lag,digest),offsets in sorted(probes.items())])
    path=out/"diagnostic_plan.json"
    if path.exists():
        assert read(path)==spec
    else:
        dump(path,spec)


def group(name):
    if name.startswith("native.decoder."):
        return "decoder"
    if name.startswith("history."):
        return "history"
    assert name.startswith(("query.","cross.","output."))
    return "interaction"


def bound_model(w,arm,path=None):
    net=model(w,arm)
    if path is not None:
        assert sha(path)==read(path.with_name("receipt.json"))["sha256"]
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    return net


def encode(net,values,bypass):
    h,x,foot=record_window(values,512,(0,612),512)
    return net(h,x,**foot,bypass=bypass),x


@torch.no_grad()
def readout(net,values,bypass):
    seen=[]
    handle=net.native.encoder.register_forward_hook(lambda _m,_a,o: seen.append(o))
    try:
        (rep,copies),x=encode(net,values,bypass)
    finally:
        handle.remove()
    base,=seen
    err=(copies.mean(0)-x).square()
    var=copies.var(0,correction=1)
    copy=(copies-x[None]).square().mean()
    torch.testing.assert_close(copy,err.mean()+0.9*var.mean(),rtol=3e-6,atol=1e-7)
    ratio=((rep-base).abs().square().mean()/base.abs().square().mean().clamp_min(1e-12)).sqrt()
    vals=(err.mean(),var.mean(),err[0,-1].mean(),var[0,-1].mean(),copy,ratio)
    return dict(zip(MEASURES,(v.item() for v in vals)),
                decomposition_error=float((copy-err.mean()-0.9*var.mean()).abs()))


def norm2(values):
    return sum(v.abs().double().square().sum().item() for v in values)


def gradient_panel(net,window,bypass,draw,scale):
    named=[(n,p) for n,p in net.named_parameters() if p.requires_grad]
    params=tuple(p for _,p in named)
    groups=[group(n) for n,_ in named]
    copy_loss=0.
    copy_grad=[torch.zeros_like(p) for p in params]
    for end in draw["copy"]:
        (_,y),x=encode(net,window(end),bypass)
        value=(y-x[None]).square().mean()/len(draw["copy"])
        for total,grad in zip(copy_grad,torch.autograd.grad(value,params)):
            total.add_(grad)
        copy_loss+=value.item()
    def score(end):
        (_,y),_=encode(net,window(end),bypass)
        return y.var(0,correction=1).mean(-1)[0,-1]
    positive=torch.stack([score(end) for end in draw["positive"]])
    negative=torch.stack([score(end) for end in draw["negative"]])
    loss=ranking_loss(positive,negative,scale,draw["weights"])
    pair_grad=torch.autograd.grad(loss,params)
    weights=np.asarray(draw["weights"])/np.sum(draw["weights"])
    margin=(torch.log1p(positive/scale)-torch.log1p(negative/scale)).detach().cpu().numpy()
    common=dict(copy_loss=copy_loss,pair_loss=loss.item(),weighted_order=float(weights@(margin>0)),
                weighted_unit_margin=float(weights@(margin>=1)),weighted_log_gap=float(weights@margin))
    rows=[]
    for name in GROUPS:
        a=[g for g,t in zip(copy_grad,groups) if t==name]
        b=[g for g,t in zip(pair_grad,groups) if t==name]
        if not a:
            continue
        nc,npair=norm2(a)**0.5,norm2(b)**0.5
        dot=sum((c.conj()*p).real.double().sum().item() for c,p in zip(a,b))
        rows.append(dict(group=name,copy_norm=nc,pair_norm=npair,pair_to_copy=npair/nc if nc else None,
                         cosine=dot/(nc*npair) if nc*npair else None,**common))
    return rows


def probe_inputs(w,d,spec,scaler):
    old=w/f"results/native_v_conditioning_20261119_v1/{d}"
    assert sha(old/"SCALER.npz")==read(old/"TASK.json")["scaler_sha256"]
    with np.load(old/"SCALER.npz") as z:
        offset,scale=z["mean"],z["std"]
    for probe in spec["probes"]:
        p=w/CONTROL/f'{d}_block{probe["block"]}.npz'
        assert sha(p)==probe["sha256"]
        with np.load(p) as bank:
            names=bank["cases"].tolist()
            for condition,key in (("clean","base"),("shift",probe["lag"]),
                                  ("amplitude",probe["lag"]+"_amp_control")):
                values=scaler.transform(bank["values"][names.index(key)].astype(np.float64)*scale+offset)
                for end in probe["offsets"]:
                    yield condition,f'{probe["block"]}:{probe["lag"]}:{end}',values[end-611:end+1].astype(np.float32)


def diagnose(w,out,d,revised):
    tick=time.monotonic()
    spec=read(out/"diagnostic_plan.json")[d]
    prior=w/PAPER
    folder=prior/d/"F_support_full_normal_block"
    assert sha(folder/"inputs.npz")==spec["support_inputs_sha256"]
    assert sha(folder/"plan.npz")==spec["support_plan_sha256"]
    with np.load(folder/"inputs.npz") as z:
        ends,footprints=z["ends"],z["footprints"]
    def window(end):
        i=np.searchsorted(ends,end)
        assert ends[i]==end
        return torch.from_numpy(footprints[i]).cuda()
    with np.load(folder/"plan.npz") as z:
        draw={k:z[k] if k=="weights" else z[k][spec["gradient_plan_step"]] for k in z.files}
    _,_,scaler,_=target_inputs(w,d)
    validation=scaler.transform(target(w,d,"SELECT")).astype(np.float32)
    origin=ROLES[d]["SELECT"][0]
    probes=tuple(probe_inputs(w,d,spec,scaler))
    source=w/DEV/"source"
    choices={k:(arm,f_checkpoint(prior,d,k),initial) for k,(arm,initial,_) in F_ARMS.items()}
    choices["history_Z"]=("history",source/"history"/"selected.pt","source")
    choices["native_Z"]=("native",source/"native"/"selected.pt","source")
    if revised:
        choices={k:(arm,f_checkpoint(out,d,k),initial) for k,(arm,initial,_) in REVISED_F.items()}
    scale=read(f_checkpoint(prior,d,"history_F").with_name("receipt.json"))["scale"]
    measurements=[]
    gradients=[]
    movement=[]
    timings=[]
    for name,(arm,path,initial) in choices.items():
        net=bound_model(w,arm,path)
        identity=sha(path)
        parent=bound_model(w,arm,source/arm/"selected.pt" if initial=="source" else None)
        old=dict(parent.named_parameters())
        for g in GROUPS:
            params=[(p.detach(),old[n].detach()) for n,p in net.named_parameters() if p.requires_grad and group(n)==g]
            if params:
                base=norm2(b for _,b in params)**.5
                move=norm2(a-b for a,b in params)**.5
                movement.append(dict(domain=d,method=name,group=g,L2=move,base_L2=base,
                                     relative_L2=move/base if base else None,checkpoint_sha256=identity))
        del old,parent
        def emit(panel,index,values):
            measurements.append(dict(domain=d,method=name,panel=panel,index=index,checkpoint_sha256=identity,
                                     **readout(net,values,arm=="native")))
        for key in ("support_normal","support_anomaly"):
            for end in spec[key]:
                emit(key,end,window(end))
        for end in spec["normal_select"]:
            j=end-origin
            emit("normal_select",end,torch.from_numpy(validation[j-611:j+1]).cuda())
        for condition,index,value in probes:
            emit("probe_"+condition,index,torch.from_numpy(value).cuda())
        gradients.extend(dict(domain=d,method=name,checkpoint_sha256=identity,**row)
                         for row in gradient_panel(net,window,arm=="native",draw,scale))
        if name in F_ARMS or name in REVISED_F:
            curve=read(path.with_name("curve.json"))
            timings.append(dict(domain=d,method=name,first40_copy=float(np.mean([r["copy"] for r in curve[:40]])),
                last40_copy=float(np.mean([r["copy"] for r in curve[-40:]])),
                first40_pair=float(np.mean([r["pair"] for r in curve[:40]])) if curve[0]["pair"] is not None else None,
                last40_pair=float(np.mean([r["pair"] for r in curve[-40:]])) if curve[0]["pair"] is not None else None))
    suffix=f"_{d}"+("_revised" if revised else "")
    save_rows(out/f"E_V{suffix}.csv",measurements)
    save_rows(out/f"gradients{suffix}.csv",gradients)
    save_rows(out/f"movement{suffix}.csv",movement)
    save_rows(out/f"curve_window_means{suffix}.csv",timings)
    dump(out/f"diagnostic_cost{suffix}.json",dict(seconds=time.monotonic()-tick,
         peak_bytes=torch.cuda.max_memory_allocated(),max_decomposition_error=max(r["decomposition_error"] for r in measurements)))


def query_distributions(w,out):
    rows=[]
    for d in ("PSM","SWAT"):
        ((_,axis,banks),),y,_=queries(w,w/PAPER,d,None)
        for (method,_),(index,score,digest) in banks.items():
            ix=np.searchsorted(index,axis)
            np.testing.assert_array_equal(index[ix],axis)
            for label in (0,1):
                sample=score[ix][y[axis]==label]
                q10,median,q90=np.quantile(sample,[.1,.5,.9])
                rows.append(dict(domain=d,method=method,label=label,n=len(sample),q10=q10,median=median,q90=q90,
                                 score_sha256=digest))
    save_rows(out/"archived_QUERY_V_distributions.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("action",choices=("plan","PSM","SWAT","query"))
    p.add_argument("--revised",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.action=="plan":
        plan(a.workspace,a.output)
    elif a.action=="query":
        query_distributions(a.workspace,a.output)
    else:
        diagnose(a.workspace,a.output,a.action,a.revised)
