"""Read-only fractional order evidence. Do not use target labels here."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from . import engine as E
from .range_norm import GLOBAL, GLOBAL_JOBS, GlobalRun, archive, read
from .data import Source, Target, tasks, digest
from .model import evaluation_masks


@torch.inference_mode()
def contextual():
    start = time.perf_counter()
    out = GLOBAL/"context"
    out.mkdir(exist_ok=True)
    for seed,_ in GLOBAL_JOBS:
        z = archive(seed).checkpoint("C","Z")
        model,_ = E.load(z)
        model.eval()
        identity = digest(z)
        assert identity == read(z.parent/"done.json")["selected_sha"]
        for task in tasks():
            file = out/f"{seed}_{task}.npz"
            if file.exists():
                continue
            target = Target(task)
            a,b = target.panels["public"]
            ends = np.linspace(a,b-1,256,dtype=np.int64)
            assert len(np.unique(ends))==256
            orders, score, fixed, err = [], [], [], []
            masks = evaluation_masks(target.x.shape[1],"cuda")
            for j in range(0,len(ends),16):
                x = target.get(ends[j:j+16])
                batch = []
                for mask in masks:
                    m = mask[None].expand(len(x),-1,-1)
                    y = model(x,m,loss=False,details=True)
                    ref = model(x,m,loss=False,alpha_override=.5)
                    batch.append(torch.stack([v["alpha"] for v in y["views"]],1))
                    err.append((y["reconstruction"]-ref["reconstruction"]).abs().mean((1,2,3)).cpu().numpy())
                    score.append(y["score"].cpu().numpy())
                    fixed.append(ref["score"].cpu().numpy())
                orders.append(torch.stack(batch,1).cpu().numpy())
            alpha = np.concatenate(orders)
            assert alpha.shape == (256,5,2,12) and np.isfinite(alpha).all()
            def avg(x):
                return np.stack(x).reshape(-1,5,16).mean(1).ravel()
            np.savez_compressed(file,ends=ends,alpha=alpha,score_change=avg(score)-avg(fixed),
                                prediction_abs_change=avg(err),checkpoint=identity)
            print(seed, task, time.perf_counter()-start, flush=True)


def original_receipts():
    source = Source()
    n = [len(source.panel("fit", d, 128)) for d in range(2)]
    scales, paired = [], []
    for seed, _ in GLOBAL_JOBS:
        for arm in ("A", "C"):
            path = archive(seed).endpoint(arm, "source")/"rank_scale.json"
            scale = read(path)
            assert scale["count"] == sum(n)
            scales.append(dict(seed=seed, arm=arm, TEP=n[0], HAI=n[1], **scale, sha=digest(path)))
        path = archive(seed).endpoint("C", "source")
        original = read(path/"done.json")
        control = read(GlobalRun(seed).endpoint("global_order","source")/"done.json")
        assert all(original[k] == control[k] for k in ("plan","parent"))
        curve = read(path/"curve.json")
        assert original["selected"] == min(curve, key=lambda x: x["select"])["step"]
        paired.append(dict(seed=seed, source_plan=original["plan"], contextual_selected=original["selected"],
                           parent=digest(path/"selected.pt"), initial=digest(path/"initial.pt"),
                           curve=digest(path/"curve.json"), warm=digest(Path(original["parent"]))))
    pd.DataFrame(scales).to_csv(GLOBAL/"source_scale.csv", index=False)
    pd.DataFrame(paired).to_csv(GLOBAL/"paired_source.csv", index=False)


def summarize():
    original_receipts()
    rows, patch, window, checkpoints, banks = [], [], [], [], []
    curves = []
    for seed, arm in GLOBAL_JOBS:
        dest = GlobalRun(seed).endpoint(arm,"source")
        for row in read(dest/"curve.json"):
            curves.append(dict(seed=seed,**row))
        names = [key for key,_ in GlobalRun(seed).model(arm).named_parameters()]
        for name in ("initial","selected","final"):
            f = dest/(name+".pt")
            z = torch.load(f,map_location="cpu",weights_only=False)
            theta = z["model"]["read.theta"]
            param, = z["optimizer"]["param_groups"]
            ix = param["params"][names.index("read.theta")]
            state = z["optimizer"]["state"].get(ix, {})
            second = float(state["exp_avg_sq"]) if state else 0.
            if z["step"]:
                assert second > 0 and state["step"].item() == z["step"]
            checkpoints.append(dict(seed=seed,which=name,step=z["step"],theta=theta.item(),
                                    alpha=theta.sigmoid().item(),checkpoint=digest(f),
                                    adam_second_moment=second))
        assert checkpoints[-1]["alpha"] != .5
        for task in tasks():
            receipt = read(GlobalRun(seed).bank(arm,task,"Z")/"receipt.json")
            assert receipt["parent"] == checkpoints[-2]["checkpoint"]
            banks.append({k:receipt[k] for k in ("seed","task","parent","bank","seconds","code")})
            with np.load(GLOBAL/"context"/f"{seed}_{task}.npz") as item:
                alpha = item["alpha"].astype(float)
                key = dict(seed=seed,task=task,checkpoint=str(item["checkpoint"]))
                center = alpha.mean((1,2,3))
                rows.append(dict(**key,mean=alpha.mean(),sd=alpha.std(),q05=np.quantile(alpha,.05),
                                 median=np.median(alpha),q95=np.quantile(alpha,.95),
                                 window_sd=center.std(),patch_sd=alpha.std(-1).mean(),
                                 score_mae=np.abs(item["score_change"]).mean(),
                                 prediction_mae=item["prediction_abs_change"].mean()))
                for j,v in enumerate(alpha.transpose(3,0,1,2)):
                    patch.append(dict(seed=seed,task=task,position=j,mean=v.mean(),sd=v.std(),
                                      q05=np.quantile(v,.05),median=np.median(v),q95=np.quantile(v,.95)))
                for j,end in enumerate(item["ends"]):
                    window.append(dict(seed=seed,task=task,index=int(end),mean=center[j],
                                       sd=alpha[j].std(),minimum=alpha[j].min(),maximum=alpha[j].max()))
    for filename,data in (("curves",curves),("orders",checkpoints),("contextual",rows),("positions",patch),
                          ("windows",window),("banks",banks)):
        pd.DataFrame(data).to_csv(GLOBAL/(filename+".csv"),index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("operation",choices=("contextual","summarize"))
    args = p.parse_args()
    if args.operation=="contextual":
        contextual()
    else:
        summarize()
