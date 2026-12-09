"""Fixed seed-2025 context repair development run. No target label reader."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import context_repair as C
from . import engine as E
from .data import Source, Target, digest, gather, tasks, write
from .model import MaskedDetector, evaluation_masks, mask_pair
from .projection_rng import preserve_normal_dropout_rng

ROOT = Path("results/lag_masked_context_repair_v1")
SEED = 2025
MICRO = 4
SCORE_BATCH = 64
PARENT_SHA = "8759a9d62191be7e87aee22aff71adf64a312a677303a38ab8ec2e56e55eb787"
OLD = Path("results/lag_masked_v1")
R0 = OLD / "models/2025/full/source/selected.pt"
TARGETS = ("PSM", "SWAT")


def read(path):
    return json.loads(path.read_text())


def folder(name):
    return ROOT / "models" / name


def is_repair(name):
    return name.startswith("repair")


def weights(name):
    if name.endswith("_P"):
        return folder("P") / "selected.pt"
    return folder(name) / ("selected.pt" if name in ("P", "raw", "repair") else "final.pt")


def thresholds():
    data = read(ROOT / "calibration.json")
    assert data["parent_sha"] == digest(weights("P"))
    return data["tau_in"], data["tau_out"]


def open_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["arm"] == "full" and saved.get("model_type", "masked") == "masked"
    model = MaskedDetector("full").cuda().eval()
    model.load_state_dict(saved["model"], strict=True)
    return model, saved


def audit_parent():
    parent = read(R0.parent / "done.json")
    assert digest(R0) == parent["selected_sha"] == PARENT_SHA
    assert parent["seed"] == SEED and parent["selected"] == 4000
    assert parent["arm"] == "full" and parent["stage"] == "source"
    rows = []
    for task in tasks():
        target = Target(task)
        base = OLD / "banks/2025/full" / task / "Z"
        receipt = read(base / "receipt.json")
        assert receipt["parent"] == PARENT_SHA
        assert receipt["bank"] == digest(base / "scores.npz")
        assert receipt["input"]["numeric"] == target.identity["numeric"]
        assert receipt["input"]["plan"] == target.identity["plan"]
        assert receipt["input"]["panels"] == target.panels
        assert receipt["window"] == 192 and receipt["mask_pairs"] == 5 and not receipt.get("intervention")
        rows.append(dict(task=task, bank=receipt["bank"], panels=target.panels,
                         numeric=target.identity["numeric"], plan=target.identity["plan"]))
    assert len(rows) == 30 and sum(row["task"].startswith("machine-") for row in rows) == 28
    write(ROOT / "parent_audit.json", dict(parent=parent, banks=rows, target_labels_read=False))


def source_batch(source, plan, domain, step):
    return torch.as_tensor(source.windows(domain, plan[f"id{domain}"][step], plan[f"end{domain}"][step]),
                           device="cuda")


def source_windows(source, domain, members, role):
    return torch.as_tensor(source.windows(domain, [i for i, _ in members], [t for _, t in members], role),
                           device="cuda")


def frozen_mask(x, seed):
    generator = torch.Generator(device=x.device).manual_seed(seed)
    return mask_pair(len(x), x.shape[-1], generator, device=x.device)


@torch.no_grad()
def normal_panel(model, source, role, repair, tau_in, compare=False):
    rows = []
    for domain in range(2):
        members = source.panel(role, domain)
        parts = []
        for offset in range(0, len(members), MICRO):
            x = source_windows(source, domain, members[offset:offset+MICRO], role)
            mask = frozen_mask(x, 704100 + domain * 10000 + offset)
            order = C.priorities(mask, 830001 + domain * 10000 + offset, shared=True)
            out = C.forward(model, x, mask, order, tau_in, repair=repair, inner=True, inspect=compare)
            row = dict(outer=float(out["outer_l0"]), mse=float(out["mse"]),
                       patch=float(out["patch"]), inner=float(out["inner"]))
            if compare:
                row.update(correction_stats(model, x, mask, out))
            parts.append((len(x), row))
        row = {key: float(np.average([d[key] for _, d in parts], weights=[n for n, _ in parts]))
               for key in parts[0][1]}
        rows.append(dict(role=role, source=("TEP", "HAI")[domain], windows=len(members), **row))
    return rows


def correction_stats(model, x, mask, out):
    # Used only on fixed normal/mechanism panels. The raw comparison shares
    # weights and mask with this function, so it isolates the forward correction.
    raw = model(x, mask, loss=False)["reconstruction"]
    original = C.patches(x)
    deltas = torch.stack([view["adjustment"] for view in out["views"]])
    visible_count = original.numel()
    return dict(trigger_rate=float((deltas != 0).sum() / visible_count),
                mean_abs_repair=float(deltas.abs().sum() / visible_count),
                raw_hidden_mse=float((raw-original).square().mean()),
                deployed_hidden_mse=float((out["reconstruction"]-original).square().mean()),
                raw_to_deployed_prediction_mae=float((raw-out["reconstruction"]).abs().mean()))


def target_component_loss(out, terms):
    if terms == (1, 1):
        return out["mse"] + .005 * out["patch"]
    if terms == (1, 0):
        return out["mse"]
    if terms == (0, 1):
        return .005 * out["patch"]
    raise ValueError(terms)


def fit_batch(model, x, repair, tau_in, *, normal, weight, inner_seed, tau_out=None,
              preserve_outer=False, target_terms=None, trace=None):
    if target_terms is not None and (normal or repair or tau_out is not None):
        raise ValueError("Component deletion is defined for the raw quadratic target only")
    metrics = []
    for offset in range(0, len(x), MICRO):
        batch = x[offset:offset+MICRO]
        mask = mask_pair(len(batch), batch.shape[-1], device=batch.device)
        order = C.priorities(mask, inner_seed + offset)
        out = C.forward(model, batch, mask, order, tau_in, repair=repair, inner=normal, tau_out=tau_out)
        risk = out["loss"] + out["inner"] if normal else out["loss"]
        if target_terms is not None:
            risk = target_component_loss(out, target_terms)
        if trace is not None:
            trace.append(C_hash(mask.detach().cpu().numpy()))
        (risk * weight * len(batch) / len(x)).backward()
        if preserve_outer and offset + MICRO < len(x):
            # Preserve the original outer-mask draw sequence between micros.
            # The legacy Dropout draws consume RNG on disposable zeros only.
            preserve_normal_dropout_rng(model, batch, mask)
        row = dict(risk=float(risk.detach()), outer=float(out["outer_l0"].detach()),
                   mse=float(out["mse"].detach()), inner=float(out["inner"].detach()) if normal else None)
        if target_terms is not None:
            row["patch"] = float(out["patch"].detach())
        metrics.append(row)
    return {key: float(np.mean([row[key] for row in metrics])) if metrics[0][key] is not None else None
            for key in metrics[0]}


def train(name, mode, task=None, *, probe_steps=None):
    E.configure(SEED)
    source_stage = mode in ("prepare", "source")
    parent = R0 if mode == "prepare" else weights("P") if mode == "source" else weights(name.split("_")[0])
    model, saved = open_model(parent)
    repair = is_repair(name)
    tau_in, tau_out = (0., None) if mode == "prepare" else thresholds()
    if not name.endswith("_h"):
        tau_out = None
    lr = 1e-3 if source_stage else 1e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if mode == "source":
        optimizer.load_state_dict(saved["optimizer"])
    source = Source()
    plan, plan_sha = source.schedule(SEED, "extend" if source_stage else "adapt",
                                    4000 if source_stage else 2000, 16 if source_stage else 8)
    target = Target(task) if task else None
    if mode == "N":
        normal_fit, normal_select = target.normal()
        normal_plan = np.random.default_rng(7012025).integers(191, len(normal_fit), size=(2000, 16))
    total = 800 if source_stage else 2000
    start = time.perf_counter()
    dst = folder(name)
    checkpoint_meta = dict(parent=str(parent), parent_sha=digest(parent), plan=plan_sha,
                           mode=mode, task=task, seed=SEED, repair=repair, tau_in=tau_in, tau_out=tau_out,
                           target_plan=target.identity["plan"] if mode == "U" else
                           (C_hash(normal_plan) if mode == "N" else None))
    curve = []
    best = np.inf
    first_step = 0
    if probe_steps is None:
        dst.mkdir(parents=True, exist_ok=True)
        latest = dst / "latest.pt"
        if latest.exists():
            previous = torch.load(latest, map_location="cpu", weights_only=True)
            assert all(previous[k] == v for k, v in checkpoint_meta.items())
            model.load_state_dict(previous["model"])
            optimizer.load_state_dict(previous["optimizer"])
            curve = previous["curve"]
            best = previous["best"]
            first_step = previous["step"]
            start -= previous["elapsed"]
        else:
            E.save(dst / "initial.pt", model, optimizer, 0, **checkpoint_meta)

    for step in range(first_step, (probe_steps or total) + 1):
        if probe_steps is None and source_stage and step % 200 == 0:
            panel = normal_panel(model, source, "select", repair, tau_in)
            risk = float(np.mean([p["outer"] + (p["inner"] if mode == "prepare" else 0.) for p in panel]))
            if not curve or curve[-1]["step"] != step:
                curve.append(dict(step=step, select=risk, panel=panel))
            if risk < best:
                best = risk
                E.save(dst / "selected.pt", model, optimizer, step, **checkpoint_meta, select=risk)
            write(dst / "curve.json", curve)
        if step == (probe_steps or total):
            break
        optimizer.zero_grad(set_to_none=True)
        metrics = {}
        if target is not None:
            torch.manual_seed(SEED * 1000000 + step * 10)
            x = gather(normal_fit, normal_plan[step]) if mode == "N" else target.get(target.plan["u"][step])
            metrics["target"] = fit_batch(model, x, repair, tau_in, normal=False, weight=1.,
                                          inner_seed=88000000+100*step, tau_out=tau_out, preserve_outer=True)
        for domain in range(2):
            plan_step = step + (800 if mode == "source" else 0)
            x = source_batch(source, plan, domain, plan_step)
            if source_stage:
                micro_metrics = []
                for offset in range(0, len(x), MICRO):
                    torch.manual_seed(SEED*100000 + plan_step*100 + domain*10 + offset)
                    micro_metrics.append(fit_batch(
                        model, x[offset:offset+MICRO], repair, tau_in, normal=True, weight=.5*MICRO/len(x),
                        inner_seed=85000000+100*plan_step+10*domain+offset))
                metrics[f"source{domain}"] = {k: float(np.mean([r[k] for r in micro_metrics]))
                                               for k in micro_metrics[0]}
            else:
                torch.manual_seed(SEED*1000000 + step*10 + domain + 1)
                metrics[f"source{domain}"] = fit_batch(model, x, repair, tau_in, normal=True, weight=.5,
                    inner_seed=89000000+100*step+10*domain, preserve_outer=True)
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
        optimizer.step()
        if probe_steps is None and ((step+1) % 100 == 0 or step == 0):
            row = dict(step=step+1, seconds=time.perf_counter()-start, grad=grad, parts=metrics)
            with (dst / "fit.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps(dict(endpoint=name, **row)), flush=True)
            E.save(latest, model, optimizer, step+1, **checkpoint_meta, curve=curve, best=best,
                   elapsed=time.perf_counter()-start)
    if probe_steps is not None:
        torch.cuda.synchronize()
        return time.perf_counter()-start
    E.save(dst / "final.pt", model, optimizer, total, **checkpoint_meta)
    diagnostic = {}
    if mode == "N":
        diagnostic["normal_target"] = fixed_target_risk(model, normal_fit, normal_select, repair, tau_in)
    if source_stage:
        selected, _ = open_model(weights(name))
        diagnostic["selected_source"] = [row for role in ("fit", "select")
                                          for row in normal_panel(selected, source, role, repair, tau_in, True)]
        if mode == "source":
            diagnostic["normal_target_at_Z"] = fixed_target_risk(selected, *Target("SWAT").normal(), repair, tau_in)
    write(dst / "diagnostics.json", diagnostic)
    write(dst / "done.json", dict(**checkpoint_meta, steps=total, selected_sha=digest(weights(name)),
                                final_sha=digest(dst / "final.pt"), seconds=time.perf_counter()-start,
                                selected_step=torch.load(weights(name), map_location="cpu", weights_only=True)["step"],
                                target_labels_read=False))


def C_hash(value):
    from hashlib import sha256
    return sha256(value.tobytes()).hexdigest()


@torch.no_grad()
def fixed_target_risk(model, fit, select, repair, tau_in):
    result = []
    for role, values in (("fit", fit), ("select", select)):
        ends = np.linspace(191,len(values)-1,min(256,len(values)-191)).astype("int64")
        parts = []
        for offset in range(0,len(ends),MICRO):
            x = gather(values,ends[offset:offset+MICRO])
            mask = evaluation_masks(x.shape[-1], x.device)[0][None].expand(len(x),-1,-1)
            order = C.priorities(mask,821611,shared=True)
            out = C.forward(model,x,mask,order,tau_in,repair=repair,inspect=True)
            parts.append((len(x), dict(outer=float(out["outer_l0"]), **correction_stats(model,x,mask,out))))
        result.append(dict(role=role, windows=len(ends),
                           **{k:float(np.average([v[k] for _,v in parts],weights=[n for n,_ in parts]))
                              for k in parts[0][1]}))
    return result


def pooled_q95(a, b):
    # Left inverse CDF of the 0.5/0.5 mixture. Integer mass avoids an
    # interpolation rule and floating-point ambiguity at the threshold.
    values = np.concatenate([a, b])
    sorted_indices = values.argsort()
    weights = np.where(sorted_indices < len(a), len(b), len(a))
    index = np.searchsorted(20*np.cumsum(weights, dtype=np.int64), 19*2*len(a)*len(b))
    return max(float(values[sorted_indices[index]]), 1e-6)


@torch.no_grad()
def calibrate():
    source = Source()
    model, _ = open_model(weights("P"))
    inner, outer, binding = [], [], []
    for domain in range(2):
        # Allocate exactly 256 windows across the preserved normal records.
        records = source.groups["fit"][domain]
        members = [(i, int(t)) for i, r in enumerate(records)
                   for t in np.linspace(191,len(r)-1,256//len(records)+int(i<256%len(records)))]
        assert len(members)==256
        arrays = ([], [])
        for offset in range(0,len(members),MICRO):
            x = source_windows(source, domain, members[offset:offset+MICRO], "fit")
            mask_seed = 910041+10000*domain+offset
            mask = frozen_mask(x, mask_seed)
            inner_seed = 920041+10000*domain+offset
            order = C.priorities(mask, inner_seed)
            out = C.forward(model,x,mask,order,0.,repair=False,inspect=True)
            for m, view in zip((mask,~mask),out["views"]):
                arrays[0].append(view["inner_error"][~m].abs().flatten().cpu().numpy())
            arrays[1].append((C.patches(x)-out["reconstruction"]).abs().flatten().cpu().numpy())
            binding.append(dict(domain=domain, members=members[offset:offset+MICRO], mask_seed=mask_seed,
                                inner_seed=inner_seed, input_sha=C_hash(x.cpu().numpy()), mask_sha=C_hash(mask.cpu().numpy())))
        inner.append(np.concatenate(arrays[0]))
        outer.append(np.concatenate(arrays[1]))
    tau_in, tau_out = pooled_q95(*inner), pooled_q95(*outer)
    zero = {arm: [row for role in ("fit","select")
                  for row in normal_panel(model,source,role,arm=="repair",tau_in,True)]
            for arm in ("raw","repair")}
    write(ROOT/"zero_source_risk.json",zero)
    write(ROOT/"calibration.json",dict(parent_sha=digest(weights("P")),tau_in=tau_in,tau_out=tau_out,
        count_per_domain=256,inner_coordinates=[len(x) for x in inner],outer_coordinates=[len(x) for x in outer],
        scale="Exact q95 left inverse of equal-domain empirical mixture, standardized units; floor 1e-6",
        source_fit_binding=binding,target_access=False))


def bank_path(name, task):
    return ROOT / "banks" / name / task


@torch.inference_mode()
def score_task(name, task):
    tau_in, _ = thresholds()
    dest = bank_path(name,task)
    cp = weights(name)
    target = Target(task)
    model, _ = open_model(cp)
    panels = target.panels if name in ("raw_P","repair_P","raw","repair") else {"query":target.panels["query"]}
    lo = min(a for a,_ in panels.values())
    hi = max(b for _,b in panels.values())
    start = time.perf_counter()
    scores = np.empty(hi-lo,dtype="float32")
    for offset in range(lo,hi,SCORE_BATCH):
        ends = np.arange(offset,min(offset+SCORE_BATCH,hi))
        scores[offset-lo:offset-lo+len(ends)] = C.score(model,target.get(ends),tau_in,is_repair(name)).cpu().numpy()
    assert np.isfinite(scores).all()
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/"scores.npz",**{f"{name}_{p}":scores[a-lo:b-lo] for p,(a,b) in panels.items()})
    write(dest/"receipt.json",dict(name=name,task=task,variant="context_repair_"+name,seed=SEED,
        parent=digest(cp),bank=digest(dest/"scores.npz"),input=dict(target.identity,panels=panels),
        calibration=digest(ROOT/"calibration.json"),window=192,mask_pairs=5,inner_seeds=list(range(821611,821616)),
        available="window endpoint only",seconds=time.perf_counter()-start,development_exposure=True))


def check_and_profile():
    audit_parent()
    E.configure(SEED)
    model, _ = open_model(R0)
    source = Source()
    plan, _ = source.schedule(SEED, "extend", 4000, 16)
    swat = Target("SWAT")
    x = swat.get(swat.plan["u"][0,:MICRO])
    mask = frozen_mask(x, 821541)
    order = C.priorities(mask, 821542)
    altered = C.window(C.patches(x) + 20*mask[...,None])
    traced = []
    modules = [model.read.order, model.read.key, model.read.value]
    hooks = [module.register_forward_hook(lambda _m,_i,v:traced.append(v.detach().clone())) for module in modules]
    try:
        with torch.no_grad():
            p0, a0 = C.view_prediction(model,x,mask,order[0],.1,repair=True,inner=False,inspect=True)
            trace0 = traced[:]
            traced.clear()
            p1, a1 = C.view_prediction(model,altered,mask,order[0],.1,repair=True,inner=False,inspect=True)
            assert torch.equal(p0[mask],p1[mask])
            assert len(trace0)==len(traced)==9 and all(torch.equal(a,b) for a,b in zip(trace0,traced))
            for k in ("q","adjustment","visible_input"):
                assert torch.equal(a0[k],a1[k]), k
            assert (a0["adjustment"] != 0).any()
    finally:
        for hook in hooks:
            hook.remove()
    with torch.no_grad():
        original = model(x,mask)
        bypass = C.forward(model,x,mask,order,1e10,repair=True,inspect=True)
        assert torch.equal(original["reconstruction"],bypass["reconstruction"])
        assert torch.equal(original["score"],bypass["score"])
        assert torch.equal(original["loss"],bypass["loss"])
        batch_score = C.score(model,x,.1,True)
        single_scores = torch.cat([C.score(model,row[None],.1,True) for row in x])
        torch.testing.assert_close(batch_score,single_scores,atol=2e-6,rtol=2e-6)
    r = torch.tensor([-.4,0.,.4],device="cuda",requires_grad=True)
    huber = C.quadratic_huber(r,.5)
    torch.testing.assert_close(huber,r.square(),atol=0,rtol=0)
    torch.testing.assert_close(torch.autograd.grad(huber.sum(),r)[0],2*r,atol=0,rtol=0)
    a = C.forward(model,x,mask,order,.1,repair=True,inner=True,inspect=True)
    assert not any(v["adjustment"].requires_grad for v in a["views"])
    assert all(v["q"].requires_grad for v in a["views"])
    inner_grad = torch.autograd.grad(a["inner"],model.head[1].weight,retain_graph=True)[0]
    assert float(inner_grad.norm())>0
    assert torch.autograd.grad(a["loss"],a["views"][0]["q"],allow_unused=True)[0] is None

    torch.manual_seed(821544)
    expected = []
    with torch.no_grad():
        model.train()
        for _ in range(4):
            m = mask_pair(len(x),x.shape[-1],device=x.device)
            expected.append(m)
            model(x,m,loss=False)
        model.eval()
        torch.manual_seed(821544)
        for index in range(4):
            m = mask_pair(len(x),x.shape[-1],device=x.device)
            assert torch.equal(m,expected[index])
            C.priorities(m,821545+index)
            preserve_normal_dropout_rng(model,x,m)
    profiles = []
    full_target = swat.get(swat.plan["u"][0])
    for mode in ("source","mixed","score"):
        for repair in (False,True):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for step in range(3):
                model.zero_grad(set_to_none=True)
                if mode == "score":
                    with torch.inference_mode():
                        a = swat.get(np.arange(swat.panels["public"][0],swat.panels["public"][0]+SCORE_BATCH))
                        C.score(model,a,.8,repair)
                else:
                    if mode=="mixed":
                        fit_batch(model,full_target,repair,.8,normal=False,weight=1.,inner_seed=912400,
                                  tau_out=.8 if repair else None,preserve_outer=True)
                    for domain in range(2):
                        batch = source_batch(source,plan,domain,0)
                        if mode=="mixed":
                            batch=batch[:8]
                        fit_batch(model,batch,repair,.8,normal=True,weight=.5,inner_seed=912600)
            torch.cuda.synchronize()
            delay = (time.perf_counter()-start)/3
            profiles.append(dict(mode=mode,repair=repair,seconds=delay,score_windows_per_second=SCORE_BATCH/delay if mode=="score" else None,
                                 peak_mib=torch.cuda.max_memory_allocated()/2**20))
    write(ROOT/"preflight.json",dict(parent_sha=PARENT_SHA,hidden_truth_isolation_exact=True,
        checked_read_modules=["order","key","value"],checked_read_invocations=3,tau_bypass_exact=True,
        huber_center_gradient_equal=True,inner_head_gradient=float(inner_grad.norm()),repair_stopped=True,
        original_four_micro_outer_masks_equal=True,train_eval_numerical_path="eval with autograd for training",
        score_batch_consistency_max_abs=float((batch_score-single_scores).abs().max()),
        placeholder_thresholds_used_only_for_probe=True,profiles=profiles,gpu=torch.cuda.get_device_name(0),
        pytorch=torch.__version__,formal_weights_written=False,target_labels_read=False))


def specification():
    rows = []
    p_done = str(folder("P")/"done.json")
    cal = str(ROOT/"calibration.json")
    rows.append(dict(id="P",kind="fit",name="P",mode="prepare",task=None,need=[],output=p_done))
    rows.append(dict(id="calibrate",kind="calibration",need=[p_done],output=cal))
    all_tasks = tasks()
    assert len(all_tasks)==30 and len([t for t in all_tasks if t.startswith("machine-")])==28
    for arm in ("raw","repair"):
        source_done = str(folder(arm)/"done.json")
        rows.append(dict(id=arm,kind="fit",name=arm,mode="source",task=None,need=[cal],output=source_done))
        for mode, target, suffix in ([("U",t,k) for t in TARGETS for k in ("q","h")]+[("S",None,""),("N","SWAT","")]):
            name = "_".join(s for s in (arm,mode,target,suffix) if s)
            done = str(folder(name)/"done.json")
            rows.append(dict(id=name,kind="fit",name=name,mode=mode,task=target,need=[source_done],output=done))
            for t in (TARGETS if mode=="S" else (target,)):
                rows.append(dict(id="score_"+name+"_"+t,kind="score",name=name,task=t,need=[done],
                                 output=str(bank_path(name,t)/"receipt.json")))
            rows.append(dict(id="mech_"+name,kind="mechanism",name=name,need=[done],
                             output=str(ROOT/"mechanisms"/name/"receipt.json")))
        for name, need in ((arm+"_P",cal),(arm,source_done)):
            for task in all_tasks:
                rows.append(dict(id="score_"+name+"_"+task,kind="score",name=name,task=task,need=[need],
                                 output=str(bank_path(name,task)/"receipt.json")))
            rows.append(dict(id="mech_"+name,kind="mechanism",name=name,need=[need],
                             output=str(ROOT/"mechanisms"/name/"receipt.json")))
    priority = {"fit":0,"calibration":0,"score":1,"mechanism":2}
    rows.sort(key=lambda row:(priority[row["kind"]],
                              0 if row.get("mode") in ("prepare","source") else 1))
    return rows


def status():
    spec = specification()
    q = ROOT/"queue"
    return dict(counts={kind:[sum(r["kind"]==kind and Path(r["output"]).exists() for r in spec),
                             sum(r["kind"]==kind for r in spec)] for kind in ("fit","calibration","score","mechanism")},
                workers=[read(p) for p in q.glob("worker*.json") if p.stem.removeprefix("worker").isdigit()],
                failed=[p.name for p in q.glob("*.failed.json")])


def worker(index):
    import fcntl
    import gc
    import os
    import traceback

    q = ROOT/"queue"
    q.mkdir(parents=True,exist_ok=True)
    check = read(ROOT/"preflight.json")
    assert check["hidden_truth_isolation_exact"] and check["parent_sha"]==PARENT_SHA
    spec = specification()
    while True:
        job,lock = None,None
        for row in spec:
            jid = row["id"]
            if Path(row["output"]).exists() or (q/(jid+".failed.json")).exists():
                continue
            if not all(Path(p).exists() for p in row["need"]):
                continue
            handle = (q/(jid+".lock")).open("a+")
            try:
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            if Path(row["output"]).exists():
                handle.close()
                continue
            job,lock = row,handle
            break
        if job is None:
            if all(Path(r["output"]).exists() for r in spec) or list(q.glob("*.failed.json")):
                return
            time.sleep(10)
            continue
        start = time.perf_counter()
        receipt = dict(worker=index,job=job["id"],kind=job["kind"],started=time.time(),pid=os.getpid())
        write(q/f"worker{index}.json",receipt)
        try:
            kind = job["kind"]
            if kind=="fit":
                train(job["name"],job["mode"],job["task"])
            elif kind=="calibration":
                calibrate()
            elif kind=="score":
                score_task(job["name"],job["task"])
            else:
                from .context_repair_results import mechanism
                mechanism(job["name"])
            assert Path(job["output"]).exists()
            write(q/(job["id"]+".completed.json"),dict(**receipt,seconds=time.perf_counter()-start))
        except Exception:
            error = traceback.format_exc()
            write(q/(job["id"]+".failed.json"),dict(**receipt,seconds=time.perf_counter()-start,error=error))
            print(error,flush=True)
            raise
        finally:
            lock.close()
            gc.collect()
            torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--status",action="store_true")
    p.add_argument("--worker",type=int)
    a=p.parse_args()
    if a.check:
        check_and_profile()
    elif a.status:
        print(json.dumps(status()))
    elif a.worker is not None:
        worker(a.worker)
    else:
        p.error("Use --check, --status or --worker INDEX")


if __name__=="__main__":
    main()
