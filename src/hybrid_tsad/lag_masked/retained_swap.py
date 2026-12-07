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
    recomposed_score_error = float(np.max(np.abs(arrays[VARIANTS[0]+"_score"]-arrays["source_native_score"])))
    assert recomposed_score_error < 1e-5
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
        reconstruction_recomposition_max_error=max_reconstruction_error,
        mask_pairs=5, mask_seed=1921605, window=192,
        available="Only at original window endpoint; unchanged QUERY axis",
        query_labels_read_during_extraction=False, batch=batch,
        forward_counts_per_mask_pair=dict(source_encoder=2,source_read=2,source_head=4,
                                          target_encoder=2,target_read=2,target_head=4),
        seconds=time.perf_counter()-start, code=digest(__file__)))
    print(json.dumps(dict(task=task,mode=target_mode,complete=True,
        seconds=time.perf_counter()-start)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--target-mode", choices=("U","N"),default="U")
    p.add_argument("--batch",type=int,default=64)
    a=p.parse_args()
    run(a.task,a.target_mode,a.batch)
