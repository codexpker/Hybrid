"""Frozen reconstruction-function swaps: explanatory readouts, never deployment.

Every diagnostic score uses the SOURCE Z patch embedding, including target
reconstructions.  The separately recorded target-native score only witnesses
the original bank; it must not be confused with a function-swap score.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import ROOT, Target, digest, write, tasks
from .engine import load, model_path, run_root
from .model import N, P, evaluation_masks
from .retained_model import source_view_components, state_digest

SEED = 2025
VARIANTS = ("source_base_source_delta", "target_base_target_delta",
            "target_base_source_delta", "source_base_target_delta")


def target_checkpoint(task, mode):
    if mode not in ("U", "N") or (mode == "N" and task != "SWAT"):
        raise ValueError("Registered swaps: all30 old U and old SWaT N only")
    return model_path(SEED, "full", mode, task) / "final.pt"


def local_components(embedding, patches, reconstruction):
    absolute = (patches - reconstruction).abs()[:, :, -1, -1]
    cosine = 1 - F.cosine_similarity(embedding(patches), embedding(reconstruction),
                                   dim=-1, eps=1e-8)[:, :, -1]
    return dict(absolute=absolute.mean(1), cosine=cosine.mean(1),
                score=(absolute + cosine).mean(1))


@torch.inference_mode()
def batch_swaps(source, target, x):
    """One encoder per model/view, full and bypass heads; no view sharing."""
    assert not source.training and not target.training
    patches = x.transpose(1, 2).unflatten(-1, (N, P))
    accum = {}
    reconstruction_error = 0.
    for mask in evaluation_masks(x.shape[-1], x.device):
        mask = mask[None].expand(len(x), -1, -1)
        views = []
        for view_mask in (mask, ~mask):
            z = source_view_components(source, x, view_mask)
            t = source_view_components(target, x, view_mask)
            views.append(dict(
                source_base_source_delta=z["base"] + z["delta"],
                target_base_target_delta=t["base"] + t["delta"],
                target_base_source_delta=t["base"] + z["delta"],
                source_base_target_delta=z["base"] + t["delta"],
                target_native=t["full"], source_native=z["full"]))
            reconstruction_error = max(reconstruction_error,
                float((views[-1]["source_base_source_delta"]-z["full"]).abs().max()),
                float((views[-1]["target_base_target_delta"]-t["full"]).abs().max()))
        for variant in VARIANTS:
            reconstruction = torch.where(mask[..., None], views[0][variant], views[1][variant])
            for name, value in local_components(source.encoder.patch_embedding, patches, reconstruction).items():
                accum.setdefault(variant+"_"+name, []).append(value)
        for model_name, model in (("source_native", source), ("target_native", target)):
            reconstruction = torch.where(mask[..., None], views[0][model_name], views[1][model_name])
            value = local_components(model.encoder.patch_embedding, patches, reconstruction)["score"]
            accum.setdefault(model_name+"_score", []).append(value)
    return {k:torch.stack(v).mean(0).cpu().numpy() for k,v in accum.items()}, reconstruction_error


def run(task, target_mode="U", batch=64):
    """Extract all four functions on the unchanged QUERY; does not read labels."""
    if task not in tasks():
        raise ValueError(task)
    path = target_checkpoint(task, target_mode)
    dst = run_root("retain_increment") / "swaps" / task / target_mode
    if (dst / "receipt.json").exists():
        return
    start = time.perf_counter()
    zpath = model_path(SEED, "full") / "selected.pt"
    source, _ = load(zpath)
    target, _ = load(path)
    source.eval().requires_grad_(False)
    target.eval().requires_grad_(False)
    before = (state_digest(source), state_digest(target))
    data = Target(task)
    lo, hi = data.panels["query"]
    values = {}
    max_reconstruction_error = 0.
    with torch.inference_mode():
        for at in range(lo, hi, batch):
            ends = np.arange(at, min(at+batch, hi))
            part, error = batch_swaps(source, target, data.get(ends))
            max_reconstruction_error = max(max_reconstruction_error, error)
            for key, array in part.items():
                values.setdefault(key, []).append(array)
            if (at-lo) % (batch*500) == 0:
                print(json.dumps(dict(task=task, mode=target_mode, end=int(ends[-1]),
                    seconds=time.perf_counter()-start)), flush=True)
    arrays = {k:np.concatenate(v) for k,v in values.items()}
    arrays["index"] = np.arange(lo,hi)
    assert all(np.isfinite(v).all() for v in arrays.values())
    replay = {}
    original_banks = {}
    for mode, checkpoint, key in (("Z", zpath, "source_native_score"),
                                  (target_mode, path, "target_native_score")):
        original = ROOT / "banks" / str(SEED) / "full" / task / mode
        receipt = json.loads((original/"receipt.json").read_text())
        assert digest(original/"scores.npz") == receipt["bank"]
        assert receipt["parent"] == digest(checkpoint)
        assert receipt["input"]["panels"]["query"] == [lo,hi]
        assert receipt["input"]["numeric"] == data.identity["numeric"]
        with np.load(original/"scores.npz") as old:
            reference = old[mode+"_query"]
        error = float(np.max(np.abs(arrays[key]-reference)))
        assert error < 1e-5, (task,mode,error)
        replay[mode] = error
        original_banks[mode] = receipt["bank"]
    assert before == (state_digest(source), state_digest(target))
    # Recomposition can incur float32 roundoff without changing the function.
    source_reference=arrays["source_native_score"]
    recomposed_source=arrays[VARIANTS[0]+"_score"]
    reconstruction_difference=np.abs(recomposed_source-source_reference)
    recomposed_score_error = float(reconstruction_difference.max())
    recomposed_relative_error = float(np.max(reconstruction_difference/np.maximum(np.abs(source_reference),1e-12)))
    # F=B+(F-B) is an algebraic identity, not an exact float32 identity.
    # A label-free magnitude panel exposed a three-ULP difference (2.29e-5
    # at score127.85); retain the original absolute check for near zero and
    # add a tight relative allowance. Scores themselves are never corrected.
    recomposition_atol,recomposition_rtol=1e-5,1e-6
    assert np.allclose(recomposed_source,source_reference,
                       atol=recomposition_atol,rtol=recomposition_rtol), (
                           task,recomposed_score_error,recomposed_relative_error)
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst/"scores.npz", **arrays)
    write(dst/"receipt.json", dict(task=task, mode=target_mode, seed=SEED,
        purpose="Frozen function swaps only; not a formal deployment version",
        source_checkpoint=digest(zpath), target_checkpoint=digest(path),
        source_state=before[0], target_state=before[1], original_banks=original_banks,
        bank=digest(dst/"scores.npz"), input=dict(data.identity, panels={"query":[lo,hi]}),
        source_embedding_checkpoint=digest(zpath),
        score_embedding="Fixed source Z encoder.patch_embedding for all four diagnostic functions",
        target_native_score="Auxiliary original target-embedding replay witness only",
        variants=list(VARIANTS), source_target_frozen=True, states_unchanged=True,
        source_native_replay_errors=replay,
        recomposed_source_score_max_error=recomposed_score_error,
        recomposed_source_score_max_relative_error=recomposed_relative_error,
        recomposition_numeric_guard=dict(atol=recomposition_atol,rtol=recomposition_rtol,
            normal_or_anomaly_labels_used=False,scores_corrected=False),
        reconstruction_recomposition_max_error=max_reconstruction_error,
        mask_pairs=5, mask_seed=1921605, window=192,
        available="Only at original window endpoint; unchanged QUERY axis",
        query_labels_read_during_extraction=False, batch=batch,
        forward_counts_per_mask_pair=dict(source_encoder=2,source_read=2,source_head=4,
                                          target_encoder=2,target_read=2,target_head=4),
        seconds=time.perf_counter()-start, code=digest(__file__)))
    print(json.dumps(dict(task=task,mode=target_mode,complete=True,
        seconds=time.perf_counter()-start)),flush=True)


def _measure_one(receipt_path):
    """Label-side evaluation, called only after the complete extraction seal."""
    import pandas as pd
    from scipy.stats import rankdata
    from sklearn.metrics import average_precision_score, roc_auc_score
    from ..native_fraction.measure import labels, volumes
    from ..left_smd_reliability_eval import independent_check
    from .attribution_analysis import events
    cfg=json.loads(Path(receipt_path).read_text())
    path=Path(receipt_path).with_name("scores.npz")
    assert digest(path)==cfg["bank"]
    with np.load(path) as bank: arrays={k:bank[k] for k in bank.files}
    ends=arrays.pop("index")
    lo,hi=cfg["input"]["panels"]["query"]
    assert np.array_equal(ends,np.arange(lo,hi))
    yall=labels(cfg["task"]);y=(yall[ends]>0).astype(int)
    cumulative=np.r_[0,np.cumsum(yall>0)]
    clean=cumulative[ends+1]-cumulative[ends-191]==0
    groups=dict(event_endpoint=y>0,full_192_normal=clean,
                normal_endpoint_event_overlap=(y==0)&(~clean))
    metrics=[];component=[];distributions=[];event_rows=[];effects=[];pairs=[]
    meta=dict(task=cfg["task"],target_mode=cfg["mode"],seed=SEED,panel="query",
              start=lo,stop=hi,points=hi-lo,positives=int(y.sum()))
    names=[v+"_score" for v in VARIANTS]+["target_native_score"]
    vectors={name:arrays[name] for name in names}
    ranks={name:rankdata(s,method="average")/len(s) for name,s in vectors.items()}
    for name,s in vectors.items():
        ap=average_precision_score(y,s);roc=roc_auc_score(y,s)
        error=float(np.max(np.abs(np.asarray(independent_check(y,s))-[ap,roc])))
        assert error<1e-10
        pr,vr=volumes(y,s)
        metrics.append(dict(**meta,readout=name,
            embedding="Old target embedding replay only" if name=="target_native_score" else "Fixed source Z embedding; diagnostic",
            AP=ap,ROC_AUC=roc,VUS_PR=pr,VUS_ROC=vr,AP_ROC_check=error,
            bank=cfg["bank"],source_checkpoint=cfg["source_checkpoint"],target_checkpoint=cfg["target_checkpoint"]))
        for group,at in groups.items():
            if not at.any():continue
            q=np.quantile(s[at],[.05,.5,.95,.99,.999])
            distributions.append(dict(**meta,readout=name,group=group,count=int(at.sum()),
                mean=float(s[at].mean()),q05=q[0],median=q[1],q95=q[2],q99=q[3],q999=q[4],
                rank_mean=float(ranks[name][at].mean())))
        for event,(a,b) in enumerate(events(yall)):
            at=(ends>=a)&(ends<b)
            if not at.any():continue
            event_rows.append(dict(**meta,readout=name,event=event,event_start=int(a),event_stop=int(b),
                query_points=int(at.sum()),score_mean=float(s[at].mean()),score_median=float(np.median(s[at])),
                rank_mean=float(ranks[name][at].mean()),rank_median=float(np.median(ranks[name][at]))))
    # Component AP/ROC are evaluated independently; they are not additive AP contributions.
    for name,s in arrays.items():
        if not name.endswith(("_absolute","_cosine")):continue
        component.append(dict(**meta,readout=name,AP=average_precision_score(y,s),ROC_AUC=roc_auc_score(y,s)))
    first,full,base,delta=[v+"_score" for v in VARIANTS]
    contrasts=[(full,first),(base,first),(delta,first),(base,full),(delta,full),
               ("target_native_score",full)]
    indexed={r["readout"]:r for r in metrics}
    for left,right in contrasts:
        pairs.append(dict(**meta,contrast=left+" - "+right,
            **{m:indexed[left][m]-indexed[right][m] for m in ("AP","ROC_AUC","VUS_PR","VUS_ROC")}))
        dr=ranks[left]-ranks[right];ds=vectors[left]-vectors[right]
        for group,at in groups.items():
            if not at.any():continue
            effects.append(dict(**meta,contrast=left+" - "+right,group=group,count=int(at.sum()),
                score_change_mean=float(ds[at].mean()),score_change_median=float(np.median(ds[at])),
                rank_change_mean=float(dr[at].mean()),rank_change_median=float(np.median(dr[at])),
                rank_decrease_fraction=float((dr[at]<0).mean())))
    return dict(entity=metrics,component_AP_ROC=component,distributions=distributions,
                events=event_rows,rank_effects=effects,paired=pairs)


def collect(workers=6):
    """Full31 post-seal explanation; never chooses a deployed function."""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from .retained_results import table
    started=time.perf_counter();root=run_root("retain_increment")/"swaps"
    required=[root/task/"U"/"receipt.json" for task in tasks()]+[root/"SWAT/N/receipt.json"]
    assert len(required)==31 and all(p.exists() for p in required),"All31 swap banks must be sealed before labels"
    receipts=[]
    numerical=[]
    for p in required:
        cfg=json.loads(p.read_text())
        assert digest(p.with_name("scores.npz"))==cfg["bank"]
        assert cfg["query_labels_read_during_extraction"] is False
        assert cfg["source_target_frozen"] and cfg["states_unchanged"]
        assert max(cfg["source_native_replay_errors"].values())<1e-5
        with np.load(p.with_name("scores.npz")) as bank:
            reference=bank["source_native_score"];value=bank[VARIANTS[0]+"_score"]
        difference=np.abs(value-reference)
        assert np.allclose(value,reference,atol=1e-5,rtol=1e-6)
        numerical.append(dict(task=cfg["task"],target_mode=cfg["mode"],
            maximum_absolute_error=float(difference.max()),
            maximum_relative_error=float(np.max(difference/np.maximum(np.abs(reference),1e-12))),
            maximum_tolerance_fraction=float(np.max(difference/(1e-5+1e-6*np.abs(reference)))),
            atol=1e-5,rtol=1e-6,scores_corrected=False))
        receipts.append(dict(path=str(p),**cfg))
    with ProcessPoolExecutor(max_workers=workers) as pool:groups=list(pool.map(_measure_one,required))
    published=root/"published";published.mkdir(parents=True,exist_ok=True)
    table(published,"recomposition_numerics",numerical)
    frames={}
    for name in groups[0]:
        frame=pd.DataFrame([row for part in groups for row in part[name]])
        frames[name]=table(published,name,frame)
    entity=frames["entity"].copy();entity["domain"]=entity.task.where(~entity.task.str.startswith("machine-"),"SMD")
    rows=[]
    for (domain,mode,readout),g in entity.groupby(["domain","target_mode","readout"]):
        expected=28 if domain=="SMD" else 1
        assert g.task.nunique()==expected and len(g)==expected
        rows.append(dict(domain=domain,target_mode=mode,readout=readout,devices=expected,training_seeds=1,
            **{m:g[m].mean() for m in ("AP","ROC_AUC","VUS_PR","VUS_ROC")}))
    table(published,"absolute",rows)
    pair=frames["paired"].copy();pair["domain"]=pair.task.where(~pair.task.str.startswith("machine-"),"SMD")
    psummary=[]
    for (domain,mode,contrast),g in pair.groupby(["domain","target_mode","contrast"]):
        row=dict(domain=domain,target_mode=mode,contrast=contrast,devices=g.task.nunique(),training_seeds=1)
        for m in ("AP","ROC_AUC","VUS_PR","VUS_ROC"):
            v=g[m].to_numpy();pos=np.maximum(v,0);gain=pos.sum()
            row.update({m:float(v.mean()),m+"_device_median":float(np.median(v)),
                m+"_wins":int((v>1e-12).sum()),m+"_ties":int((np.abs(v)<=1e-12).sum()),m+"_losses":int((v< -1e-12).sum()),
                m+"_largest_positive_share":float(pos.max()/gain) if gain else None})
        psummary.append(row)
    table(published,"paired_summary",psummary)
    event=frames["events"]
    event_summary=[]
    for (task,mode,readout),g in event.groupby(["task","target_mode","readout"]):
        event_summary.append(dict(task=task,target_mode=mode,readout=readout,events=len(g),
            event_equal_mean_rank=float(g.rank_mean.mean()),event_equal_mean_score=float(g.score_mean.mean()),
            largest_event_points=int(g.query_points.max()),query_event_points=int(g.query_points.sum())))
    table(published,"event_summary",event_summary)
    write(published/"identities.json",receipts)
    write(published/"collection.json",dict(swap_tasks=31,SMD_devices=28,seed=SEED,
        extraction_labels_read=False,evaluation_only_after_all_banks_sealed=True,
        no_training=True,no_new_deployment_score=True,all_diagnostic_embeddings="source Z",
        original_target_embedding_only_in="target_native_score replay reference",
        diagnostic_extraction_process_seconds=sum(r["seconds"] for r in receipts),
        CPU_collection_seconds=time.perf_counter()-started,
        code=digest(__file__),max_AP_ROC_check=float(entity.AP_ROC_check.max())))
    return published


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task")
    p.add_argument("--collect",action="store_true")
    p.add_argument("--target-mode", choices=("U","N"),default="U")
    p.add_argument("--batch",type=int,default=64)
    a=p.parse_args()
    if a.collect:collect()
    elif a.task:run(a.task,a.target_mode,a.batch)
    else:p.error("Provide --task or --collect")
