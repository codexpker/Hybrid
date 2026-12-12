"""One full-network fitting and streaming scoring API for source and Z/U/N/F."""
import csv,json,time,math,os,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .model import MaskedDetector,mask_pair,evaluation_masks
from .data import ROOT,Source,Target,write,digest,gather

# Captured at process import, before any later deployment can change disk files.
_CODE_FILES=sorted(Path(__file__).parent.rglob("*.py"))
CODE_SHA=hashlib.sha256(b"".join(
    str(p.relative_to(Path(__file__).parent)).replace(chr(92),"/").encode()+b"\0"+
    p.read_bytes().replace(b"\r\n",b"\n") for p in _CODE_FILES)).hexdigest()

def configure(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed);np.random.seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def run_root(update_rule="all"):
    if update_rule=="all":return ROOT
    if update_rule=="freeze_read":return ROOT.parent/"lag_masked_read_frozen_v1"
    if update_rule=="retain_increment":return ROOT.parent/"lag_masked_retained_increment_v1"
    raise ValueError(update_rule)

def model_path(seed,arm,stage="source",task=None,update_rule="all"):
    return run_root(update_rule)/"models"/str(seed)/arm/(stage if task is None else stage+"_"+task)

def save(path,m,opt,step,**meta):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict() if opt else None,
                    step=step,arm=m.arm,code=CODE_SHA,model_type=getattr(m,"model_type","masked"),**meta),tmp)
    os.replace(tmp,path)

def load(path):
    z=torch.load(path,map_location="cpu",weights_only=False)
    if z.get("model_type")=="retained_increment":
        from .retained_model import RetainedIncrementDetector
        m=RetainedIncrementDetector(MaskedDetector("full")).cuda()
    elif z.get("model_type")=="receiver_conditioned_range":
        from .receiver_conditioned import ReceiverConditioned
        m=ReceiverConditioned().cuda()
    elif z.get("model_type") in ("l2", "layer_norm"):
        m=MaskedDetector(z["arm"], post_norm=z["model_type"]).cuda()
    else:m=MaskedDetector(z["arm"],restore_range=z.get("model_type")=="range_restored").cuda()
    m.load_state_dict(z["model"])
    return m,z

def source_loss(model,src,panel,domain,micro=4):
    vals=[]
    with torch.no_grad():
        for j in range(0,len(panel),micro):
            rows=panel[j:j+micro]
            x=torch.as_tensor(src.windows(domain,[v[0] for v in rows],[v[1] for v in rows],"select"),device="cuda")
            # Frozen plan independent of global training RNG and checkpoint.
            g=torch.Generator(device="cuda").manual_seed(704100+domain*10000+j)
            mask=mask_pair(len(x),x.shape[-1],g,device="cuda")
            out=model(x,mask)
            vals.append([len(x),out["loss"].item(),out["mse"].item(),out["contrast"].item()])
    a=np.asarray(vals);return (a[:,0,None]*a[:,1:]).sum(0)/a[:,0].sum()

def train_source(seed,arm,stage="source",micro=4,*,experiment=None):
    if stage not in ("warm","source") or (stage=="warm" and arm!="base"):
        raise ValueError((arm,stage))
    dst=model_path(seed,arm,stage) if experiment is None else experiment.endpoint(arm,stage)
    if (dst/"done.json").exists():return
    configure(seed);src=Source()
    initial=(MaskedDetector(arm) if experiment is None else experiment.model(arm)).cuda()
    parent=None;parent_step=0
    if stage!="warm":
        parent=model_path(seed,"base","warm")/"selected.pt"
        if not parent.exists():raise FileNotFoundError(parent)
        if experiment is not None:
            experiment.verify_warm(parent)
        base,parent_config=load(parent)
        parent_step=parent_config["step"]
        result=initial.load_state_dict(base.state_dict(),strict=False)
        assert not result.unexpected_keys
        assert all(k.startswith("read.") for k in result.missing_keys)
    m=initial
    optimizer=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    plan,sha=src.schedule(seed,"warm" if stage=="warm" else "extend",4000,16)
    panels=[src.panel("select",d) for d in range(2)]
    dst.mkdir(parents=True,exist_ok=True)
    if not (dst/"initial.pt").exists():save(dst/"initial.pt",m,optimizer,0,parent=str(parent),plan=sha)
    best=math.inf;history=[];start=time.perf_counter();begin=0
    if (dst/"latest.pt").exists():
        resume=torch.load(dst/"latest.pt",map_location="cpu",weights_only=False)
        assert resume["plan"]==sha
        m.load_state_dict(resume["model"]);optimizer.load_state_dict(resume["optimizer"])
        begin=resume["step"]
        history=json.loads((dst/"curve.json").read_text())
        best=min(r["select"] for r in history)
        start-=history[-1]["seconds"]
    for step in range(begin,4001):
        if step%200==0:
            m.eval();v=[source_loss(m,src,panels[d],d,micro) for d in range(2)]
            avg=float(np.mean([a[0] for a in v]))
            row=dict(step=step,select=avg,TEP_loss=float(v[0][0]),HAI_loss=float(v[1][0]),
                     TEP_mse=float(v[0][1]),HAI_mse=float(v[1][1]),
                     TEP_contrast=float(v[0][2]),HAI_contrast=float(v[1][2]),
                     seconds=time.perf_counter()-start)
            history.append(row);write(dst/"curve.json",history)
            if avg<best:
                best=avg;save(dst/"selected.pt",m,optimizer,step,parent=str(parent),plan=sha,select=avg)
            save(dst/"latest.pt",m,optimizer,step,parent=str(parent),plan=sha)
            print(json.dumps(dict(seed=seed,arm=arm,stage=stage,**row)),flush=True)
            if step==4000:break
        m.train(experiment is None);optimizer.zero_grad(set_to_none=True)
        fitvals=[]
        for d in range(2):
            for j in range(0,16,micro):
                # Identical stochastic exposure for every extension arm; extra read has no dropout.
                torch.manual_seed(seed*100000+step*100+d*10+j)
                x=torch.as_tensor(src.windows(d,plan[f"id{d}"][step,j:j+micro],
                                                 plan[f"end{d}"][step,j:j+micro]),device="cuda")
                out=m(x);(out["loss"]*.5*len(x)/16).backward()
                fitvals.append([d,float(out["loss"].detach()),float(out["mse"].detach())])
        grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
        optimizer.step()
        if (step+1)%200==0:
            row=dict(step=step+1,TEP_fit=float(np.mean([r[1] for r in fitvals if r[0]==0])),
                     HAI_fit=float(np.mean([r[1] for r in fitvals if r[0]==1])),grad=grad)
            with (dst/"fit.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
    save(dst/"final.pt",m,optimizer,4000,parent=str(parent),plan=sha)
    selected=torch.load(dst/"selected.pt",map_location="cpu",weights_only=False)
    write(dst/"done.json",dict(seed=seed,arm=arm,stage=stage,steps=4000,
          selected=selected["step"],selected_sha=digest(dst/"selected.pt"),
          plan=sha,parent=str(parent),parent_selected_step=parent_step,
          selected_composed_step=parent_step+selected["step"],seconds=time.perf_counter()-start,
          parameters=sum(p.numel() for p in m.parameters())))

def fit_batch(m,x,coefficient,micro=4,*,eval_training=False):
    total=0.
    for j in range(0,len(x),micro):
        batch=x[j:j+micro]
        if eval_training:
            from .projection_rng import preserve_normal_dropout_rng
            mask=mask_pair(len(batch),batch.shape[-1],device=batch.device)
            out=m(batch,mask)
        else:
            out=m(batch)
        w=coefficient*len(batch)/len(x)
        (w*out["loss"]).backward();total+=float(out["loss"].detach())*len(batch)/len(x)
        if eval_training and j+micro<len(x):
            preserve_normal_dropout_rng(m,batch,mask)
    return total

def fit_scale(seed,arm,m,src,*,source_folder=None):
    p=(source_folder if source_folder is not None else model_path(seed,arm))/"rank_scale.json"
    if p.exists():return json.loads(p.read_text())["scale"]
    m.eval();scores=[]
    with torch.no_grad():
        for d in range(2):
            rows=src.panel("fit",d,128)
            for j in range(0,len(rows),4):
                z=rows[j:j+4]
                x=torch.as_tensor(src.windows(d,[r[0] for r in z],[r[1] for r in z]),device="cuda")
                scores.extend(m.score(x).cpu().tolist())
    a=np.asarray(scores)
    scale=max(float(np.median(np.abs(a-np.median(a)))),1e-6)
    write(p,dict(scale=scale,median=float(np.median(a)),count=len(a),
                 permission="normal SOURCE FIT only",definition="unscaled MAD, lower bound 1e-6"))
    return scale

def train_target(seed,arm,mode,task=None,micro=4,update_rule="all",*,experiment=None):
    if experiment is not None and update_rule!="all":
        raise ValueError("Range experiment uses ordinary whole-network updates")
    dst=(model_path(seed,arm,mode,task,update_rule) if experiment is None
         else experiment.endpoint(arm,mode,task))
    if (dst/"done.json").exists():return
    configure(seed+44000);src=Source()
    if mode not in ("U","S","N","scratch_N","F","normal_support","scratch_F"):
        raise ValueError(mode)
    source_folder=model_path(seed,arm) if experiment is None else experiment.endpoint(arm,"source")
    parent=source_folder/"selected.pt"
    scale=None
    if mode in ("scratch_F","scratch_N"):
        # No project network or learned project score statistic is loaded.
        configure(seed);m=(MaskedDetector(arm) if experiment is None else experiment.model(arm)).cuda()
        initialization=f"random architecture seed{seed}; no project network pretraining"
        # Scratch F must use its OWN lawful SOURCE FIT score scale.
        if mode=="scratch_F":
            vals=[]
            with torch.no_grad():
                m.eval()
                for d in range(2):
                    rows=src.panel("fit",d,128)
                    for j in range(0,len(rows),micro):
                        z=rows[j:j+micro];x=torch.as_tensor(src.windows(d,[r[0] for r in z],[r[1] for r in z]),device="cuda")
                        vals.extend(m.score(x).cpu().tolist())
            v=np.asarray(vals);scale=max(float(np.median(np.abs(v-np.median(v)))),1e-6)
    else:
        m,_=load(parent)
        initialization=f"source checkpoint {digest(parent)}"
        if mode in ("F","normal_support"):scale=fit_scale(seed,arm,m,src,source_folder=source_folder)
    if update_rule=="freeze_read":
        if (seed,arm)!=(2025,"full") or mode not in ("N","U","S") or (mode!="S" and task not in ("PSM","SWAT")):
            raise ValueError("Frozen-read contract permits only the five registered endpoints")
        m.read.requires_grad_(False)
    elif update_rule=="retain_increment":
        from .data import tasks
        if (seed,arm)!=(2025,"full") or mode not in ("U","S") or (mode=="U" and task not in tasks()) or (mode=="S" and task is not None):
            raise ValueError("Retained-increment contract permits only 30 U and one shared S")
        from .retained_model import RetainedIncrementDetector
        m=RetainedIncrementDetector(m).cuda()
    target=None if mode=="S" else Target(task)
    is_f=mode in ("F","normal_support","scratch_F")
    if is_f and not target.identity["eligible"]:raise ValueError("Pre-existing F qualification insufficient")
    count=240 if is_f else 2000
    plan,sha=src.schedule(seed,"adapt",2000,8)
    opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=1e-4,weight_decay=1e-4)
    dst.mkdir(parents=True,exist_ok=True)
    if not (dst/"initial.pt").exists():save(dst/"initial.pt",m,opt,0,parent=initialization,reference_z=str(parent),plan=sha,rank_scale=scale)
    nfit=nselect=None
    rng=np.random.default_rng(7012025)
    if mode in ("N","scratch_N"):
        nfit,nselect=target.normal()
        normal_plan=rng.integers(191,len(nfit),size=(2000,16))
        np.save(dst/"normal_plan.npy",normal_plan)
    start=time.perf_counter();begin=0
    if (dst/"latest.pt").exists():
        resume=torch.load(dst/"latest.pt",map_location="cpu",weights_only=False)
        assert resume["plan"]==sha and resume["rank_scale"]==scale
        m.load_state_dict(resume["model"]);opt.load_state_dict(resume["optimizer"])
        begin=resume["step"]
        records=[json.loads(v) for v in (dst/"curve.jsonl").read_text().splitlines()]
        start-=records[-1]["seconds"]
    monitor=None
    if update_rule=="freeze_read":
        from .permissions import PermissionMonitor
        monitor=PermissionMonitor(m,opt,src,target,nfit,nselect,normal_plan if nfit is not None else None,dst,parent,mode)
        monitor.begin(begin)
    elif update_rule=="retain_increment":
        from .retained_monitor import RetainedMonitor
        monitor=RetainedMonitor(m,opt,src,target,dst,parent,mode)
        monitor.begin(begin)
    for step in range(begin,count):
        m.train(experiment is None);opt.zero_grad(set_to_none=True);losses={}
        torch.manual_seed(seed*1000000+step*10)
        if mode!="S":
            key="copy" if is_f else "u"
            x=(gather(nfit,normal_plan[step]) if mode in ("N","scratch_N")
               else target.get(target.plan[key][step]))
            losses["target"]=fit_batch(m,x,1.,micro,eval_training=experiment is not None)
        for d in range(2):
            # Source masking/dropout is identical in U and S even when target forward is removed.
            torch.manual_seed(seed*1000000+step*10+d+1)
            x=torch.as_tensor(src.windows(d,plan[f"id{d}"][step],plan[f"end{d}"][step]),device="cuda")
            losses[f"source{d}"]=fit_batch(m,x,.5,micro,eval_training=experiment is not None)
        if mode in ("F","scratch_F"):
            # Five fixed pairs, dropout disabled: exactly the deployed masked score.
            m.eval();terms=[]
            pos=target.plan["positive"][step];neg=target.plan["negative"][step]
            wt=np.asarray(target.plan["weights"],dtype="float32");wt=wt/wt.sum()
            for j in range(0,len(pos),micro):
                sp=m.score(target.get(pos[j:j+micro]))
                sn=m.score(target.get(neg[j:j+micro]))
                q=F.softplus(1+(sn-sp)/scale)
                term=(q*torch.as_tensor(wt[j:j+micro],device="cuda")).sum()
                term.backward();terms.append(float(term.detach()))
            losses["pair"]=sum(terms)
        grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
        if monitor is not None:monitor.before_update(step)
        opt.step()
        if monitor is not None:monitor.after_update(step)
        if (step+1)%100==0 or step==0:
            row=dict(step=step+1,seconds=time.perf_counter()-start,grad=grad,**losses)
            with (dst/"curve.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
            print(json.dumps(dict(task=task,arm=arm,mode=mode,**row)),flush=True)
            save(dst/"latest.pt",m,opt,step+1,parent=initialization,reference_z=str(parent),plan=sha,rank_scale=scale)
    save(dst/"final.pt",m,opt,count,parent=initialization,reference_z=str(parent),plan=sha,rank_scale=scale)
    if monitor is not None:monitor.finish(count)
    if nselect is not None:
        normal_diagnostic(m,nfit,nselect,dst,micro)
    write(dst/"done.json",dict(seed=seed,arm=arm,mode=mode,task=task,steps=count,
             parent=(digest(parent) if mode not in ("scratch_F","scratch_N") else digest(dst/"initial.pt")),
             reference_z=digest(parent),initialization=initialization,
             plan=sha,rank_scale=scale,seconds=time.perf_counter()-start,
             checkpoint=digest(dst/"final.pt"),target_labels_read=False,
             update_rule=update_rule,
             support_qualification=target.f_qualification if is_f else None))

def normal_diagnostic(m,fit,select,dst,micro):
    m.eval();rows=[]
    with torch.no_grad():
        for name,x in (("FIT",fit),("SELECT",select)):
            ends=np.linspace(191,len(x)-1,min(256,len(x)-191)).astype("int64")
            for j in range(0,len(ends),micro):
                batch=gather(x,ends[j:j+micro]);o=m(batch,evaluation_masks(x.shape[-1],"cuda")[0][None].expand(len(batch),-1,-1))
                rows.append(dict(role=name,count=len(batch),mse=float(o["mse"]),loss=float(o["loss"])))
    write(dst/"normal_diagnostic.json",rows)

def score_target(seed,arm,stage,task,batch=16,intervention=None,update_rule="all",*,experiment=None,public_only=False):
    target=Target(task);intervention=intervention or {}
    name=stage+("_"+next(iter(intervention)) if intervention else "")
    dst=(run_root(update_rule)/"banks"/str(seed)/arm/task/name if experiment is None
         else experiment.bank(arm,task,name))
    if (dst/"receipt.json").exists():return
    if experiment is None:
        path=(model_path(seed,arm)/"selected.pt" if stage=="Z" else
              model_path(seed,arm,stage,None if stage=="S" else task,update_rule)/"final.pt")
    else:
        path=experiment.checkpoint(arm,stage,task)
    m,_=load(path);m.eval();out={};start=time.perf_counter()
    # Union public/QUERY numeric footprints. Includes QUERY tails cropped out of public axis.
    score_panels=(target.panels if stage in ("Z","N","scratch_N") else
                  {"query":target.panels["query"]})
    if public_only:
        if stage != "Z":
            raise ValueError("The fixed public-only comparison uses frozen Z.")
        score_panels = {"public": score_panels["public"]}
    lo=min(x[0] for x in score_panels.values());hi=max(x[1] for x in score_panels.values())
    whole=np.empty(hi-lo,dtype="float32")
    with torch.inference_mode():
        for e in range(lo,hi,batch):
            ends=np.arange(e,min(e+batch,hi))
            whole[e-lo:e-lo+len(ends)]=m.score(target.get(ends),**intervention).cpu().numpy()
            if experiment is not None and (e-lo)%(batch*512)==0 and e>lo:
                print(json.dumps(dict(task=task,arm=arm,stage=stage,windows=e-lo,total=hi-lo,
                                      seconds=time.perf_counter()-start)),flush=True)
    assert np.isfinite(whole).all()
    for panel,(a,b) in score_panels.items():
        out[f"{stage}_{panel}"]=whole[a-lo:b-lo]
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/"scores.npz",**out)
    write(dst/"receipt.json",dict(task=task,seed=seed,variant="lag_masked_"+arm+"_"+name,
          parent=digest(path),bank=digest(dst/"scores.npz"),input=dict(target.identity,panels=score_panels),
          checkpoint=str(path),intervention=intervention,update_rule=update_rule,support_qualification=target.f_qualification,seconds=time.perf_counter()-start,
          window=192,available="window endpoint only",mask_pairs=5,code=CODE_SHA))
    print(json.dumps(dict(scored=task,arm=arm,stage=stage,seconds=time.perf_counter()-start)),flush=True)
