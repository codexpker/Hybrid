"""Read-only post-read diagnostics and synchronized inference measurements."""
import argparse
import gc
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import engine as E
from .data import Source, Target, digest
from .model import evaluation_masks
from .range_norm import ROOT, archive, read


def panel(model, x, op):
    model.restore_range = op == "restored"
    model.post_norm = None if model.restore_range else op
    model.zero_grad(set_to_none=True)
    cache = []
    def capture(module, inputs, result):
        e, r = inputs[0], result[0]
        e.retain_grad()
        r.retain_grad()
        cache.append((e, r))
    hook = model.read.register_forward_hook(capture)
    scores, hidden = [], []
    for mask in evaluation_masks(x.shape[-1], x.device):
        out = model(x, mask.expand(len(x), -1, -1), details=True)
        (out["loss"]/5).backward()
        scores.append(out["score"].detach())
        hidden.extend([view["head_input"].detach() for view in out["views"]])
    hook.remove()
    params = {key: torch.cat([p.grad.flatten() for p in module.parameters() if p.grad is not None])
              for key, module in model.named_children()}
    for i, name in enumerate(("e", "r")):
        params[name] = torch.cat([pair[i].grad.flatten() for pair in cache])
    norms = torch.cat([e.detach().double().norm(dim=-1).flatten() for e, _ in cache])
    return torch.stack(scores).mean(0), torch.cat(hidden), norms, params


def diagnose():
    src = Source()
    rows = []
    for seed in (2025, 2026, 2027):
        model, _ = E.load(archive(seed).checkpoint("C", "Z"))
        model.eval()
        for d, name in enumerate(("TEP", "HAI")):
            ids, ends = zip(*src.panel("select", d, count=32))
            for j in range(0, len(ids), 4):
                x = torch.as_tensor(src.windows(d, ids[j:j+4], ends[j:j+4], "select"), device="cuda")
                s0, h0, norms, g0 = panel(model, x, "restored")
                for op in ("l2", "layer_norm"):
                    s, h, _, g = panel(model, x, op)
                    row = dict(seed=seed, source=name, first=j, windows=len(x), operation=op,
                               count=norms.numel(), e_min=norms.min().item(), e_max=norms.max().item(),
                               e_mean=norms.mean().item(), e_sd=norms.std().item(),
                               h_mean=(h-h0).norm(dim=-1).mean().item(),
                               score_mae=(s-s0).abs().mean().item(), score_max=(s-s0).abs().max().item())
                    for k in g:
                        u, v = g0[k].double(), g[k].double()
                        row[k+"_relative"] = ((u-v).norm()/u.norm()).item()
                        row[k+"_cos"] = torch.cosine_similarity(u, v, dim=0).item()
                    rows.append(row)
        print(seed, rows[-2], flush=True)
    out = pd.DataFrame(rows)
    assert np.isfinite(out.select_dtypes("number")).all().all()
    out.to_csv(ROOT/"interventions.csv", index=False)


def inference(name, x):
    if name in ("A", "C"):
        model, _ = E.load(archive(2025).checkpoint(name, "Z"))
        return model.eval(), torch.inference_mode()(lambda: model.score(x))
    if name == "TimeRadar":
        from ..native_v_conditioning import fixed_native_rng, load_native
        model = load_native(Path.cwd(), "cuda")
        def score():
            with fixed_native_rng(x.device):
                copies = model(x[:, -100:], norm=0, mask_mode="c", copies=10)[1]
            return copies.var(0, correction=1).mean(-1)[0, -1]
        return model, score
    from ..left_baseline import model_runtime, load_expected_checkpoint, author_numpy_scores
    cfg = read(Path("results/left_psm_R_score_seed2025_20261101_v1/score.APPROVED.json"))
    root = Path(cfg["source_root"])
    _, left, _ = model_runtime(cfg, root)
    model = left(SimpleNamespace(**read(root/"configs/PSM/model_configs_Left.json"))).cuda()
    path = Path(cfg["checkpoint"]["path"])
    assert digest(path) == cfg["checkpoint"]["sha256"]
    load_expected_checkpoint(model, torch.load(path, map_location="cpu", weights_only=True),
                             cfg["expected_thop_keys"])
    def score():
        values = model.infer(x, None, None, None)[0].cpu().numpy()
        return author_numpy_scores([values])[1]
    return model.eval(), score


@torch.no_grad()
def measure(name, x):
    model, score = inference(name, x)
    linear = {}
    def mac(module, inputs, output):
        key = (module.in_features, module.out_features)
        linear[key] = linear.get(key, 0) + output.numel()*module.in_features
    hooks = [m.register_forward_hook(mac) for m in model.modules() if isinstance(m, nn.Linear)]
    score()
    for hook in hooks:
        hook.remove()
    for _ in range(20):
        score()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(100):
        start = time.perf_counter()
        result = score()
        torch.cuda.synchronize()
        times.append(time.perf_counter()-start)
    assert torch.isfinite(torch.as_tensor(result)).all()
    width = x.shape[-1]
    # Ten views, 12 patches, real and imaginary matrix products.
    matrix = 120*(2*16**3 + 2*width*7*16**2 + 2*4*width*width*7*16)
    return dict(model=name, channels=width, batch=len(x), gpu=torch.cuda.get_device_name(),
                pytorch=torch.__version__, warmups=20, trials=len(times), dtype=str(x.dtype),
                parameters=sum(p.numel() for p in model.parameters()),
                linear_mac_per_window=sum(linear.values())//len(x),
                dense_products_mac_per_window=(sum(linear.values())//len(x) + (matrix if name=="C" else 0))
                if name in ("A","C") else None, median_ms=np.median(times)*1000,
                p95_ms=np.quantile(times,.95)*1000, windows_per_second=len(x)/np.mean(times),
                allocated_mib=torch.cuda.max_memory_allocated()/2**20)


def bench(name):
    E.configure(2025)
    rows = []
    for task in (["PSM","SWAT","machine-1-1"] if name in ("A","C") else ["PSM"]):
        normal = Target(task).normal()[1]
        for batch in ([1] if name=="TimeRadar" else [1, 32]):
            x = torch.tensor(np.stack([normal[i:i+192] for i in range(batch)]), device="cuda")
            rows.append(measure(name, x))
            print(rows[-1], flush=True)
            del x
            gc.collect()
            torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(ROOT/f"efficiency_{name}.csv", index=False)


def receipts():
    """Keep the reconstruction and score identities without moving tensors."""
    from .range_norm import JOBS, NormRun, tasks
    history, scores = [], []
    for seed, arm in JOBS:
        run = NormRun(seed)
        path = run.endpoint(arm, "source")
        for point in read(path/"curve.json"):
            history.append(dict(seed=seed, arm=arm, **point))
        for task in tasks():
            r = read(run.bank(arm, task, "Z")/"receipt.json")
            assert r["window"] == 192 and r["mask_pairs"] == 5
            assert r["available"] == "window endpoint only" and not r["intervention"]
            scores.append(dict(seed=seed,arm=arm,task=task,bank=r["bank"],seconds=r["seconds"],
                               checkpoint=r["parent"],code=r["code"]))
    assert len(history)==126 and len(scores)==180
    pd.DataFrame(history).to_csv(ROOT/"curves.csv", index=False)
    pd.DataFrame(scores).to_csv(ROOT/"scoring.csv", index=False)




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["diagnose","receipts","A","C","TimeRadar","LEFT"])
    option = parser.parse_args().operation
    if option == "diagnose":
        diagnose()
    elif option == "receipts":
        receipts()
    else:
        bench(option)
