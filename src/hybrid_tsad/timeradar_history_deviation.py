"""Fixed window-level contextual deviation, learned with balanced temporal edits."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .native_v_conditioning import sha
from .native_v_replay import optimizer
from .timeradar_history_context import record_window
from .timeradar_history_experiment import model, pools, get_source, save
from .timeradar_history_paper import DEV, FROZEN, read, scoring_input
from .trajectory_experiment import dump, target
from .left_multisource import target_inputs


def actual_history(h, arm):
    return torch.zeros_like(h) if arm == "null" else h


def response(m, arm, window):
    h, x, meta = window
    _, copies, d = m(actual_history(h, arm), x, **meta, deviation=True)
    return copies, d


def edits(x, seed):
    rng = np.random.default_rng(seed)
    channels = x.shape[-1]
    group = torch.zeros(channels, dtype=torch.bool, device=x.device)
    group[rng.permutation(channels)[:channels//2].tolist()] = True
    delay = int(rng.choice([2, 4, 6]))
    start = int(rng.integers(8, 29))
    envelope = x.new_zeros(100)
    envelope[start:start+64] = torch.linspace(0, torch.pi, 64, device=x.device).sin().square()
    def shift(offset):
        return x + envelope[None, :, None] * (x.roll(offset, 1) - x)
    plus, minus = shift(delay), shift(-delay)
    return plus, minus, torch.where(group, plus, minus), torch.where(group, minus, plus)


def quartet(m, arm, window, seed):
    h, x, meta = window
    views = edits(x, seed)
    distances = torch.stack([response(m, arm, (h, v, meta))[1].mean() for v in views])
    contrast = distances[2:].mean() - distances[:2].mean()
    # Temperature 0.1; derivative magnitude at zero contrast is below one.
    loss = 0.1 * F.softplus((0.1 - contrast) / 0.1)
    return loss, contrast


@torch.no_grad()
def select_panel(m, arm, records, draws):
    copy, contrast = [], []
    for j, draw in enumerate(draws):
        win = get_source(records, draw, "cuda")
        y, _ = response(m, arm, win)
        copy.append(float((y-win[1]).square().mean()))
        contrast.append(float(quartet(m, arm, win, 900000+j)[1]))
    return dict(copy=float(np.mean(copy)), contrast=float(np.mean(contrast)),
                proxy_wins=sum(v > 0 for v in contrast), windows=len(draws))


def fit(w, out, arm, *, plan_root=DEV, source_records=pools):
    assert arm in ("full", "null", "self_history", "fine_history")
    dest = out/"source"/arm
    dest.mkdir(parents=True, exist_ok=True)
    data = source_records(w)
    with np.load(w/plan_root/"plans.npz") as plans:
        draws, selected_draws = plans["source"], plans["select"]
    m = model(w, arm if arm in ("self_history", "fine_history") else "history")
    opt = optimizer(m)
    start = time.monotonic()
    best = np.inf
    curve, selected = [], []
    for step in range(241):
        if step % 40 == 0:
            row = dict(step=step, **select_panel(m, arm, data["select"], selected_draws))
            selected.append(row)
            if row["copy"] < best:
                best = row["copy"]
                save(dest/"selected.pt", dict(step=step, model=m.state_dict(), arm=arm))
            print("SELECT", arm, row, flush=True)
        if step == 240:
            break
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:
            g["lr"] = 1e-4 * min(1, (step+1)/24)
        copy, auxiliary = 0., 0.
        for j, draw in enumerate(draws[step]):
            win = get_source(data["fit"], draw, "cuda")
            h, x, meta = win
            y, _ = response(m, arm, win)
            if step == j == 0:
                with torch.no_grad():
                    original = m(actual_history(h, arm), x, **meta)[1]
                    torch.testing.assert_close(y, original, atol=0, rtol=0)
                    views = edits(x, 2025000)
                    e = [(v-x).square().sum() for v in views]
                    torch.testing.assert_close(e[0]+e[1], e[2]+e[3])
                    torch.testing.assert_close(views[0]+views[1], views[2]+views[3])
            loss = (y-x).square().mean()
            (loss/32).backward()
            copy += float(loss.detach())/32
            if j < 2:
                pair, _ = quartet(m, arm, win, 2025000 + step*2+j)
                if step == j == 0:
                    gradients = torch.autograd.grad(pair, [m.query.weight, m.history.patch.weight,
                        m.cross.out_proj.weight, m.native.decoder.state_dict(keep_vars=True)[next(iter(m.native.decoder.state_dict()))]],
                        allow_unused=True, retain_graph=True)
                    check = [None if g is None else float(g.norm()) for g in gradients]
                    assert check[0] > 0 and check[2] > 0 and check[3] is None
                    if arm == "full":
                        assert check[1] > 0
                (pair/2).backward()
                auxiliary += float(pair.detach())/2
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        if step == 0:
            decoder = next(p for p in m.native.decoder.parameters() if p.grad is not None and p.grad.norm()>0)
            before = decoder.detach().clone()
        opt.step()
        if step == 0:
            assert not torch.equal(before, decoder)
            dump(dest/"first_update.json", dict(pair_grads_query_patch_cross_decoder=check,
                decoder_changed=True, native_forward_equal=True, balanced_energy=True, copy=copy, pair=auxiliary))
        curve.append(dict(step=step+1, copy=copy, auxiliary=auxiliary))
    dump(dest/"select.json", selected)
    dump(dest/"curve.json", curve)
    dump(dest/"receipt.json", dict(arm=arm, steps=240,
         selected_step=min(selected,key=lambda r:(r["copy"],r["step"]))["step"],
         sha256=sha(dest/"selected.pt"), seconds=time.monotonic()-start,
         peak_bytes=torch.cuda.max_memory_allocated(), plan=sha(w/plan_root/"plans.npz"),
         source_plan_root=str(plan_root), parameters=sum(p.numel() for p in m.parameters()),
         trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)))


def restore(w, out, arm, *, plan_root=DEV):
    m = model(w, arm if arm in ("self_history", "fine_history") else "history")
    if arm == "initial":
        return m, "official-plus-seed2025-initial-context"
    root = w/plan_root/"source/history" if arm == "copy" else out/"source"/arm
    path = root/"selected.pt"
    digest = sha(path)
    assert digest == read(root/"receipt.json")["sha256"]
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return m, digest


@torch.no_grad()
def extract(w, out, arm, task, part, parts):
    start = time.monotonic()
    m, parent = restore(w, out, arm)
    with np.load(w/DEV/"plans.npz") as p:
        if task == "replay":
            keys = np.unique(p["replay"].reshape(-1,3),axis=0)
        elif task == "scale":
            keys = p["source"][:2].reshape(-1,3)
        elif task.endswith("_U"):
            keys = np.unique(p[task.split("_")[0]]) + 99
    if task in ("scale", "replay"):
        records = pools(w)["fit"]
        def window(key):
            return get_source(records, key, "cuda")
    elif task.endswith("_F"):
        domain = task.split("_")[0]
        support = w/FROZEN/domain/"F_support_full_normal_block"
        assert sha(support/"inputs.npz")==read(support/"support.json")["inputs_sha256"]
        with np.load(support/"inputs.npz") as z:
            keys, values = z["ends"], z["footprints"]
        def window(key):
            v = torch.as_tensor(values[np.searchsorted(keys,key)], device="cuda")
            return record_window(v,512,(0,612),512)
    else:
        domain = task.split("_")[0]
        if task.endswith("_U"):
            _,_,sc,_ = target_inputs(w,domain)
            x=sc.transform(target(w,domain,"U")).astype(np.float32)
            origin=0
        else:
            x,origin,(a,b)=scoring_input(w,domain,"F" if arm=="initial" else "public")
            keys=np.arange(a,b)
        values=torch.as_tensor(x,device="cuda")
        def window(key):
            return record_window(values,int(key)-origin-99,(0,len(values)),512)
    batch=keys[len(keys)*part//parts:len(keys)*(part+1)//parts]
    dest=out/"features"/arm/task
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/f"{part}.npz"
    if path.with_suffix(".json").exists():
        assert read(path.with_suffix(".json"))["sha256"]==sha(path)
        return
    raw=[]
    for key in batch:
        y,d=response(m,arm,window(key))
        raw.append(torch.cat([y.var(0,correction=1).mean(-1)[0,-1:].reshape(1),
                              d[:5].mean(0), d[5:].mean(0)]))
    array=torch.stack(raw).cpu().numpy()
    assert array.shape==(len(batch),129) and np.isfinite(array).all()
    np.savez(path, keys=batch, features=array)
    dump(path.with_suffix(".json"),dict(sha256=sha(path),parent=parent,part=part,parts=parts,
        points=len(batch),seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","extract"))
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("arm",choices=("full","null","copy","initial"))
    p.add_argument("--task")
    p.add_argument("--part",type=int,default=0)
    p.add_argument("--parts",type=int,default=1)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.action=="fit":
        fit(a.workspace,a.output,a.arm)
    else:
        extract(a.workspace,a.output,a.arm,a.task,a.part,a.parts)
