"""Fixed seed-2025 range restoration matrix on the original W192 protocol."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from . import engine as E
from .data import Source, Target, digest, tasks, write
from .model import MaskedDetector, RANGE_EPS, W, evaluation_masks, mask_pair, restore_read_range

ROOT = Path("results/lag_masked_range_restoration_v1")
SEED = 2025
ARMS = dict(A="base", B="full", C="full", D="alpha0", E="alpha1", F="self", G="lag0")
TARGETS = ("PSM", "SWAT")
CORE = ("A", "B", "C")
WARM_SHA = "29c4e4fe0d23419b308f3ac84ba1ff539570b3953efbbe695968f93e5fcbf199"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class RangeExperiment:
    def endpoint(self, arm, stage, task=None):
        return ROOT / "models" / arm / (stage if task is None else f"{stage}_{task}")

    def bank(self, arm, task, stage):
        return ROOT / "banks" / arm / task / stage

    def checkpoint(self, arm, stage, task=None):
        if stage == "Z":
            return self.endpoint(arm, "source") / "selected.pt"
        return self.endpoint(arm, stage, None if stage == "S" else task) / "final.pt"

    def model(self, arm):
        return MaskedDetector(ARMS[arm], restore_range=arm not in ("A", "B"))

    def verify_warm(self, path):
        meta = read(path.with_name("done.json"))
        assert path == E.model_path(SEED, "base", "warm") / "selected.pt"
        assert meta["selected_sha"] == digest(path) == WARM_SHA
        assert meta["stage"] == "warm" and meta["seed"] == SEED and meta["selected"] == 3800


RUN = RangeExperiment()


def target_endpoints():
    for arm in CORE:
        yield arm, "S", None
        yield arm, "N", "SWAT"
        for task in TARGETS:
            for mode in ("U", "F", "normal_support"):
                yield arm, mode, task
    for task in TARGETS:
        yield "C", "scratch_F", task


def targets_for_scoring():
    for task in TARGETS:
        for arm in ARMS:
            yield arm, "Z", task
    for arm, mode, task in target_endpoints():
        for target in TARGETS if task is None else (task,):
            yield arm, mode, target
    machines = [task for task in tasks() if task not in TARGETS]
    assert len(machines) == 28
    for task in machines:
        for arm in ARMS:
            yield arm, "Z", task


def initial_model(arm, warm):
    E.configure(SEED)
    model = RUN.model(arm).cuda().eval()
    status = model.load_state_dict(warm, strict=False)
    assert not status.unexpected_keys and all(k.startswith("read.") for k in status.missing_keys)
    return model


def max_error(a, b):
    return float((a-b).abs().max())


def preflight():
    parent = E.model_path(SEED, "base", "warm") / "selected.pt"
    RUN.verify_warm(parent)
    packet = torch.load(parent, map_location="cpu", weights_only=True)
    source = Source()
    p, source_sha = source.schedule(SEED, "extend", 4000, 16)
    p_adapt, adapt_sha = source.schedule(SEED, "adapt", 2000, 8)
    assert source_sha == read(E.model_path(SEED, "full")/"done.json")["plan"]
    assert packet["arm"]=="base"
    old_initial = torch.load(E.model_path(SEED, "full")/"initial.pt", map_location="cpu", weights_only=True)
    assert old_initial["parent"] == str(parent) and old_initial["plan"] == source_sha
    models = {arm: initial_model(arm, packet["model"]) for arm in ARMS}
    assert all(torch.equal(v.cpu(), old_initial["model"][k]) for k,v in models["B"].state_dict().items())
    for arm in ARMS:
        assert all(torch.equal(v.cpu(), models["B"].state_dict()[k].cpu())
                   for k,v in models[arm].state_dict().items())
    f_qualification = {}
    for task in TARGETS:
        target = Target(task)
        assert target.identity["eligible"] and target.f_qualification["legal_W192_normal_ends"] == 321
        f_qualification[task] = target.f_qualification
    x = torch.as_tensor(source.windows(0,p["id0"][0,:4],p["end0"][0,:4]),device="cuda")
    mask = evaluation_masks(x.shape[-1],x.device)[0][None].expand(len(x),-1,-1)
    a,b,c = (models[arm] for arm in CORE)
    out_a,out_b,out_c = (model(x,mask) for model in (a,b,c))
    initial_output = max(max_error(out_a["reconstruction"],o["reconstruction"]) for o in (out_b,out_c))
    initial_score = max(max_error(out_a["score"],o["score"]) for o in (out_b,out_c))
    for out in (out_a,out_b,out_c):
        out["loss"].backward()
    ga=dict(a.encoder.named_parameters())
    gc=dict(c.encoder.named_parameters())
    encoder_gradient=max(max_error(ga[k].grad,gc[k].grad) for k in ga)
    output_gradient=float(c.read.output.weight.grad.norm())
    assert max(initial_output,initial_score,encoder_gradient)<2e-6 and output_gradient>0
    assert torch.count_nonzero(c.read.value.weight.grad)==0
    opt=torch.optim.AdamW(c.parameters(),lr=1e-3,weight_decay=1e-4)
    torch.nn.utils.clip_grad_norm_(c.parameters(),1.,error_if_nonfinite=True);opt.step()
    opt.zero_grad(set_to_none=True)
    c(x,mask)["loss"].backward()
    value_grad=float(c.read.value.weight.grad.norm())
    before=c.read.value.weight.detach().clone()
    torch.nn.utils.clip_grad_norm_(c.parameters(),1.,error_if_nonfinite=True);opt.step()
    change=max_error(before,c.read.value.weight)
    assert value_grad>0 and change>0
    with torch.no_grad():
        first,info=c.view(x,mask,details=True)
        xx=x.transpose(1,2).unflatten(-1,(12,16))
        changed=xx.masked_fill(mask[...,None],163.).flatten(-2).transpose(1,2)
        other,twin=c.view(changed,mask,details=True)
        assert torch.equal(first,other)
        assert all(torch.equal(info[k],twin[k]) for k in ("alpha","delta","legal","attention","head_input"))
        enc,head=info["encoded"],info["head_input"]
        excess=(head.square().sum(-1)-enc.square().sum(-1)).max()
        assert float(excess)<=RANGE_EPS+2e-6
        no_visible=torch.ones_like(mask)
        empty,empty_info=c.view(x,no_visible,details=True)
        assert empty_info["delta"].count_nonzero()==0 and not empty_info["legal"].any()
        assert torch.equal(empty,c.head(empty_info["encoded"]))
    e=torch.randn(64,device="cuda",requires_grad=True)
    r=(-e.detach()+1e-7).requires_grad_()
    near=restore_read_range(e,r)
    gradients=torch.autograd.grad(near.sum(),(e,r))
    assert torch.isfinite(near).all() and all(torch.isfinite(g).all() for g in gradients)
    benchmark=profile(models,source,p,p_adapt)
    write(ROOT/"preflight.json",dict(parent_sha=WARM_SHA,source_plan=source_sha,adapt_plan=adapt_sha,
        F_support=f_qualification,initial_reconstruction_max=initial_output,initial_score_max=initial_score,
        encoder_gradient_max=encoder_gradient,read_output_gradient=output_gradient,
        read_value_subsequent_gradient=value_grad,read_value_actual_update=change,
        max_norm_squared_excess=float(excess),near_zero_gradient_max=float(max(g.abs().max() for g in gradients)),
        hidden_truth_isolated=True,empty_read_exact=True,benchmark=benchmark,code=E.CODE_SHA))


def profile(models, source, normal_plan, adapt_plan):
    rows={}
    swat=Target("SWAT")
    for arm in CORE:
        x=swat.get(swat.plan["u"][0])
        model=models[arm]
        records={}
        for name,plan,count in (("source",normal_plan,16),("U",adapt_plan,8),("F",adapt_plan,8)):
            replay=[torch.as_tensor(source.windows(i,plan[f"id{i}"][0],plan[f"end{i}"][0]),device="cuda")
                    for i in range(2)]
            if name=="F":
                positive=swat.get(swat.plan["positive"][0])
                negative=swat.get(swat.plan["negative"][0])
                support=swat.get(swat.plan["copy"][0])
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
            durations=[]
            for iteration in range(3 if name!="F" else 2):
                torch.cuda.synchronize();start=time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                if name!="source":
                    E.fit_batch(model,support if name=="F" else x,1.,eval_training=True)
                for batch in replay:
                    E.fit_batch(model,batch,.5,eval_training=name!="source")
                if name=="F":
                    for i in range(0,len(positive),4):
                        (torch.nn.functional.softplus(1+model.score(negative[i:i+4])-
                            model.score(positive[i:i+4])).sum()/len(positive)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                torch.cuda.synchronize();durations.append(time.perf_counter()-start)
            records[name+"_step_seconds"]=float(np.median(durations[1:]))
        with torch.inference_mode():
            ends=swat.plan["u"][:4].reshape(-1)
            x64=swat.get(ends)
            model.score(x64);torch.cuda.synchronize()
            start=time.perf_counter()
            for _ in range(8):
                model.score(x64)
            torch.cuda.synchronize()
            records["SWAT_score_windows_per_second"]=512/(time.perf_counter()-start)
        rows[arm]=records
    return rows


def jobs(analysis_ready=False):
    ready=ROOT/"preflight.json"
    for arm in ARMS:
        output=RUN.endpoint(arm,"source")/"done.json"
        yield ("fit",arm,"source",None),output,ready
    for arm,mode,task in target_endpoints():
        yield ("fit",arm,mode,task),RUN.endpoint(arm,mode,task)/"done.json",RUN.endpoint(arm,"source")/"done.json"
    for arm,mode,task in targets_for_scoring():
        training=RUN.endpoint(arm,"source" if mode=="Z" else mode,
                              None if mode in ("Z","S") else task)
        yield ("score",arm,mode,task),RUN.bank(arm,task,mode)/"receipt.json",training/"done.json"
    if analysis_ready:
        for arm,mode,task in [(a,"Z",None) for a in ARMS]+list(target_endpoints()):
            training=RUN.endpoint(arm,"source" if mode=="Z" else mode,task)
            name=job_name(("diagnose",arm,mode,task))
            yield ("diagnose",arm,mode,task),ROOT/"diagnostics"/name/"receipt.json",training/"done.json"
        yield ("diagnose","C","interface",None),ROOT/"diagnostics/diagnose_C_interface/receipt.json",ready


def job_name(job):
    return "_".join(s for s in job if s is not None)


def worker(device):
    import fcntl
    import os
    import subprocess
    folder=ROOT/"queue"
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/f"GPU{device}.lock").open("a+") as device_lock:
        fcntl.flock(device_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            analysis_ready=(ROOT/"analysis.ready").exists()
            listed=tuple(jobs(analysis_ready))
            selected=None
            for job,output,need in listed:
                name=job_name(job)
                failed=folder/(name+".failed.json")
                if output.exists() or failed.exists() or not need.exists():
                    continue
                with (folder/(name+".lock")).open("a+") as lease:
                    try:
                        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if output.exists() or failed.exists():
                        continue
                    selected=name
                    start=time.time()
                    meta=dict(job=name,gpu=device,pid=os.getpid(),started=start)
                    write(folder/f"GPU{device}.json",meta)
                    with (folder/(name+".log")).open("a") as log:
                        result=subprocess.run([sys.executable,"-m",__spec__.name,
                                               *[s for s in job if s is not None]],stdout=log,
                                              stderr=subprocess.STDOUT,check=False)
                    receipt=dict(**meta,seconds=time.time()-start,returncode=result.returncode,
                                 produced=output.exists())
                    write(folder/(name+".run.json"),receipt)
                    if result.returncode or not output.exists():
                        write(failed,receipt)
                break
            if selected is None:
                write(folder/f"GPU{device}.json",dict(job=None,gpu=device,pid=os.getpid()))
                if analysis_ready and all(output.exists() for _,output,_ in listed):
                    return
                time.sleep(10)


def dispatch(action,arm,mode,task):
    if action=="fit" and mode=="source":
        E.train_source(SEED,arm,experiment=RUN)
    elif action=="fit":
        E.train_target(SEED,arm,mode,task,experiment=RUN)
    elif action=="score":
        E.score_target(SEED,arm,mode,task,batch=64,experiment=RUN)
    else:
        from .range_restoration_diagnostics import diagnose
        diagnose(arm,mode,task)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","worker","fit","score","diagnose"))
    parser.add_argument("arm",nargs="?")
    parser.add_argument("mode",nargs="?")
    parser.add_argument("task",nargs="?")
    args=parser.parse_args()
    if args.action=="preflight":
        preflight()
    elif args.action=="worker":
        worker(int(args.arm))
    else:
        dispatch(args.action,args.arm,args.mode,args.task)
