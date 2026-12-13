"""Read-only deterministic audit of the fixed support experiment on machine-3-4."""
import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch

from . import engine as E
from .data import Target, Source, digest
from .range_confirmation import ConfirmationRun, tensor_equal
from .range_paper_train import PaperRun
from .range_restoration import read
from .range_norm import GLOBAL

TASK = "machine-3-4"


def equal_state(a, b):
    if isinstance(a, torch.Tensor):
        # Adam's scalar step can reside on CPU even when moments are on GPU.
        return a.dtype == b.dtype and torch.equal(a, b.to(a.device))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_state(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(map(lambda t: equal_state(*t), zip(a, b)))
    return a == b


def flat(model, gradient=False):
    return torch.cat([((p.grad if p.grad is not None else torch.zeros_like(p))
                      if gradient else p.detach()).flatten() for p in model.parameters()])


def replay(seed, arm):
    started = time.perf_counter()
    run = ConfirmationRun(seed) if seed == 2025 else PaperRun(seed)
    E.configure(seed+44000)
    src = Source()
    target = Target(TASK)
    plan, fingerprint = src.schedule(seed, "adapt", 2000, 8)
    z = run.endpoint(arm, "source")/"selected.pt"
    model, _ = E.load(z)
    model.eval()
    copies = target.plan["copy"]
    pos, neg = target.plan["positive"], target.plan["negative"]
    assert pos.shape == neg.shape == (240,15) and copies.shape == (240,32)
    assert pos.min() >= 2734+99 and pos.max() < 3520
    assert neg.min() >= 512+99 and neg.max() < 1024
    assert copies.min() >= 512+191 and copies.max() < 1024
    assert 3520 <= target.panels["query"][0]-191
    wt = np.asarray(target.plan["weights"],dtype="float32")
    wt = wt / wt.sum()
    assert wt.shape == (15,) and (wt > 0).all()
    logs, paths, arrays = {}, {}, {}
    for mode in ("F", "normal_support"):
        dst = run.endpoint(arm,mode,TASK)
        paths[mode] = dst
        receipt = read(dst/"done.json")
        assert receipt["mode"] == mode and receipt["plan"] == fingerprint
        assert receipt["steps"] == 240 and receipt["parent"] == digest(z)
        assert receipt["support_qualification"] == target.f_qualification
        assert receipt["checkpoint"] == digest(dst/"final.pt")
        initial = torch.load(dst/"initial.pt",map_location="cpu",weights_only=False)
        assert tensor_equal(initial["model"], model.cpu().state_dict()) and not initial["optimizer"]["state"]
        model.cuda()
        bank = run.bank(arm,TASK,mode)
        result = read(bank/"receipt.json")
        assert result["parent"] == receipt["checkpoint"] and digest(bank/"scores.npz") == result["bank"]
        arrays[mode] = np.load(bank/"scores.npz")[mode+"_query"]
        logs[mode] = {r["step"]:r for r in map(json.loads,(dst/"curve.jsonl").read_text().splitlines())}
        assert set(logs[mode]) == {1,100,200}
    assert paths["F"] != paths["normal_support"]
    assert np.array_equal(*arrays.values())
    assert digest(paths["F"]/"final.pt") == digest(paths["normal_support"]/"final.pt")
    scale = read(z.parent/"rank_scale.json")["scale"]
    assert scale == receipt["rank_scale"] == read(paths["F"]/"done.json")["rank_scale"]
    opt = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    assert equal_state(opt.state_dict(), initial["optimizer"])
    rows = []
    for step in range(240):
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(seed*1000000+step*10)
        losses = [E.fit_batch(model,target.get(copies[step]),1.,4,eval_training=True)]
        for d in range(2):
            torch.manual_seed(seed*1000000+step*10+d+1)
            x = torch.as_tensor(src.windows(d,plan[f"id{d}"][step],plan[f"end{d}"][step]),device="cuda")
            losses.append(E.fit_batch(model,x,.5,4,eval_training=True))
        # Independent counterfactual has identical weights, gradients, moments and step.
        other = copy.deepcopy(model)
        baseline = torch.optim.AdamW(other.parameters(),lr=1e-4,weight_decay=1e-4)
        baseline.load_state_dict(copy.deepcopy(opt.state_dict()))
        for p,t in zip(model.parameters(),other.parameters()):
            if p.grad is not None:
                t.grad = p.grad.clone()
        base_grad = flat(other,True)
        # Capture the incoming ranking gradients BEFORE fp32 accumulation.
        pair_grad = [torch.zeros_like(p) for p in model.parameters()]
        hooks = [p.register_hook(lambda g, t=t: accumulate(g,t))
                 for p,t in zip(model.parameters(),pair_grad)]
        terms, batch = [], []
        for j in range(0,15,4):
            sp = model.score(target.get(pos[step,j:j+4]))
            sn = model.score(target.get(neg[step,j:j+4]))
            arg = 1+(sn-sp)/scale
            q = torch.nn.functional.softplus(arg)
            batch.append(torch.stack([sp,sn,arg,q]).detach())
            loss = (q*torch.as_tensor(wt[j:j+4],device="cuda")).sum()
            loss.backward()
            terms.append(float(loss.detach()))
        for h in hooks:
            h.remove()
        g = torch.cat([t.flatten() for t in pair_grad])
        sp,sn,arg,q = torch.cat(batch,1).cpu().numpy()
        pre = flat(model)
        delta = flat(model,True)-base_grad
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
        torch.nn.utils.clip_grad_norm_(other.parameters(),1.,error_if_nonfinite=True)
        post = flat(model,True)-flat(other,True)
        opt.step()
        baseline.step()
        par = flat(model)-flat(other)
        row = dict(seed=seed,arm=arm,step=step+1,scale=scale,
                   positive_mean=sp.mean(),negative_mean=sn.mean(),
                   gap_min=(sp-sn).min(),gap_max=(sp-sn).max(),arg_min=arg.min(),arg_max=arg.max(),
                   q_min=q.min(),q_max=q.max(),q_zero=int((q==0).sum()),pair=sum(terms),
                   rank_grad=float(g.double().norm()),rank_max=float(g.abs().max()),grad=grad,
                   pre_clip_delta=float(delta.double().norm()),post_clip_delta=float(post.double().norm()),
                   step_norm=float((flat(model)-pre).double().norm()),adam_delta=float(par.double().norm()))
        if step+1 in logs["F"]:
            ref = logs["F"][step+1]
            assert np.allclose(losses,[ref[k] for k in ("target","source0","source1")],rtol=2e-6,atol=0)
            assert np.isclose(ref["pair"],row["pair"],atol=0,rtol=1e-4), (ref,row)
            assert np.isclose(ref["grad"],grad,rtol=2e-6,atol=0)
            print(row,flush=True)
        rows.append(row)
    for mode,path in paths.items():
        final = torch.load(path/"final.pt",map_location="cuda",weights_only=False)
        assert tensor_equal(final["model"], model.state_dict())
        assert equal_state(final["optimizer"],opt.state_dict())
    dest = GLOBAL/"audit"
    dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/f"{seed}_{arm}.csv",index=False)
    E.write(dest/f"{seed}_{arm}.json",dict(seed=seed,arm=arm,seconds=time.perf_counter()-started,
            checkpoint=digest(paths["F"]/"final.pt"),plan=fingerprint,source=digest(z),
            support_plan=target.f_qualification["new_plan_sha"],score_arrays_equal=True,
            final_model_and_adam_exact=True))
    print("reproduced", seed, arm,flush=True)


def accumulate(gradient, target):
    target.add_(gradient.detach())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,choices=(2025,2026,2027),default=[2025,2026,2027])
    args = parser.parse_args()
    for seed in args.seeds:
        for arm in ("A","C"):
            if not (GLOBAL/"audit"/f"{seed}_{arm}.json").exists():
                replay(seed,arm)
