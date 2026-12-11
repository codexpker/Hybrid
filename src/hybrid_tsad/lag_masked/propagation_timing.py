"""Balanced early/late propagation with frozen endpoint scores."""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import LAGS, P, W, evaluation_masks
from .receiver_visibility import BANKS, fixed_scores, normal_permutation

ROOT = Path("results/lag_masked_propagation_timing_v1")
CONDITIONS = tuple(itertools.product((4, 8, 16), (.04, .4)))
CELLS = ("EE", "LL", "EL", "LE", "clean_ref")
ARMS = ("A", "B", "C", "D", "E", "F", "G", "group_mean")
SEEDS = (2025, 2026, 2027)
CLEAN = (2026128000, 2026129000)
RECORDS = 96
TOL = 1e-6


def inputs(bank_id, lag, noise):
    from ..native_fraction.receiver_probe import generate

    _, seed, _ = BANKS[bank_id]
    pulse = 2 * np.exp(-(((np.arange(384) - (384 - 5 - lag)) / 4) ** 2))
    late = np.r_[np.zeros(3), pulse[:-3]]
    # Only the tail enters the evaluator. The discarded prefix absorbs the
    # generator's periodic initial condition and any negligible pulse tail.
    signals = []
    for waveform in (pulse, late):
        signals.append((waveform[-W:], .8 * np.roll(waveform, lag)[-W:]))
    rows, perms = [], []
    for position in range(RECORDS):
        this = seed + position
        rng = np.random.default_rng(this)
        drive = rng.normal(size=(384, 4))
        noise_path = rng.normal(size=(384, 4)) * noise
        perm = normal_permutation(this, lag, noise)
        base = np.column_stack([drive, .8 * np.roll(drive, lag, axis=0) + noise_path])[-W:]
        edits, views = [], []
        for send, receive in ((0, 0), (1, 1), (0, 1), (1, 0)):
            edit = np.zeros_like(base)
            edit[:, 0] = signals[send][0]
            edit[:, 4] = signals[receive][1]
            edits.append(edit)
            views.append((base + edit)[:, perm].astype("float32"))
        for values in (np.asarray(edits), np.asarray(views)):
            # Whole trajectories and their per-time values, endpoint
            # magnitudes and energies have the same per-channel multiset.
            for channel in range(8):
                a, b, c, d = values[:, :, channel]
                assert (np.array_equal(a, c) and np.array_equal(b, d)) or (
                    np.array_equal(a, d) and np.array_equal(b, c))
        for cell, kind in ((0, "propagated"), (2, "delay")):
            original = generate(this, lag, noise, kind, n=384)[0][-W:]
            assert np.array_equal(views[cell], original)
        clean = generate(CLEAN[bank_id] + position, lag, noise, n=384)[0][-W:]
        rows.append([*views, clean])
        perms.append(perm)
    return (np.asarray(rows).transpose(1, 0, 2, 3), np.asarray(perms),
            float(signals[0][1][-1]), float(signals[1][1][-1]))


@torch.inference_mode()
def score(model, x, receiver, diagnose):
    local, systems, bypass = [], [], []
    for single in evaluation_masks(x.shape[-1], x.device):
        mask = single[None].expand(len(x), -1, -1)
        out = model(x, mask, loss=False, details=diagnose)
        local.append(out["local"][:, :, -1, -1])
        systems.append(out["score"])
        if diagnose:
            estimate = [model.head(a["encoded"]) for a in out["views"]]
            base = torch.where(mask[..., None], *estimate)
            base_local, _ = fixed_scores(model, x, base)
            i = torch.arange(len(x), device=x.device)
            error = (out["reconstruction"] - base)[i, receiver, -1, -1].abs()
            bypass.append(torch.stack((base_local[i, receiver], error), dim=-1))
    system = torch.stack(systems).mean(0)
    variables = torch.stack(local).mean(0)
    torch.testing.assert_close(system,variables.mean(1),atol=2e-6,rtol=2e-6)
    return variables.cpu().numpy(), system.cpu().numpy(), (torch.stack(bypass).mean(0).cpu().numpy() if bypass else None)


def normal_error(x, perm, lag):
    """All arrived peers and known normal Gaussian pairs, endpoint residual only."""
    i = np.arange(len(x))[:, None]
    inverse = perm.argsort(-1)
    paired = np.take_along_axis(inverse, (perm + 4) % 8, axis=1)
    reference = .8 * x[i, W-1-lag, paired]
    # Every driver endpoint's follower would arrive outside this window.
    reference[perm < 4] = 0
    return np.abs(x[:, -1] - reference)


def localize_history(x, visible, receiver, sender, lag, *, scores=False):
    proposals = []
    support = None
    for candidate, shift in itertools.product(range(x.shape[-1]), LAGS):
        if candidate == receiver:
            continue
        end = np.arange(shift, W-P)
        has = visible[receiver, end] & visible[candidate, end-shift]
        if (candidate, shift) == (sender, lag):
            support = int(has.sum())
        a, b = x[end[has], receiver], x[end[has]-shift, candidate]
        if len(a) >= 16 and a.std() > 0 and b.std() > 0:
            proposals.append((abs(np.corrcoef(a,b)[0,1]), candidate, shift))
    proposals.sort(key=lambda t: (-t[0], t[1], t[2]))
    if scores:
        return {(c, l): corr for corr, c, l in proposals}
    rank = next((i for i, (_, c, l) in enumerate(proposals, 1) if (c,l)==(sender,lag)), None)
    return rank, support, len(proposals)


@torch.inference_mode()
def locate(model, normal, perm, lag, *, common_audit=False):
    """History and attention evaluated in the same receiver-hidden clean view."""
    rows = []
    for start in range(0, len(normal), 16):
        a = torch.as_tensor(normal[start:start+16], device="cuda")
        p = perm[start:start+len(a)]
        send, receive = (p==0).argmax(-1), (p==4).argmax(-1)
        i = torch.arange(len(a), device=a.device)
        si, ri = torch.as_tensor(send, device=a.device), torch.as_tensor(receive, device=a.device)
        lag_id = LAGS.index(lag)
        key = si*len(LAGS) + lag_id
        for ordinal, fixed in enumerate(evaluation_masks(a.shape[-1], a.device)):
            m = fixed[None].expand(len(a), -1, -1)
            tokens = []
            hook = model.read.key.register_forward_pre_hook(lambda _, arguments: tokens.append(arguments[0]))
            try:
                out = model(a, m, loss=False, details=True)
            finally:
                hook.remove()
            first = m[i, ri, -1]
            token = torch.where(first[:,None,None,None], tokens[0][:,-1], tokens[1][:,-1])
            v1, v2 = out["views"]
            e = torch.where(first[:,None], v1["encoded"][i,ri,-1], v2["encoded"][i,ri,-1])
            attn = torch.where(first[:,None,None], v1["attention"][i,-1,:,ri], v2["attention"][i,-1,:,ri])
            legal = torch.where(first[:,None,None], v1["legal"][i,-1,:,ri], v2["legal"][i,-1,:,ri])
            q = model.read.query(e)[:,None] + model.read.band
            code_term = torch.nn.functional.linear(token[...,25:], model.read.key.weight[:,25:])
            shared = (code_term * q[:,:,None]).sum(-1).unflatten(-1,(a.shape[-1], len(LAGS)))/4
            shared_spread = (shared-shared[...,:1]).abs().flatten(1).max(1).values
            assert float(shared_spread.max()) < 1e-6
            weighted = (attn*model.read.band_weight(e).softmax(-1)[...,None]).sum(1)
            value = weighted[i,key]
            same = weighted.unflatten(-1,(a.shape[-1],len(LAGS)))[i,si]
            same_legal = legal[i,0].unflatten(-1,(a.shape[-1],len(LAGS)))[i,si]
            allowed = legal[i,0,key]
            lower = (weighted > value[:,None]) & legal[:,0]
            tied = (weighted == value[:,None]) & legal[:,0]
            global_rank = 1 + lower.sum(1) + .5*(tied.sum(1)-1)
            sender_rank = 1 + ((same>value[:,None]) & same_legal).sum(1) + .5*(((same==value[:,None]) & same_legal).sum(1)-1)
            numeric = torch.stack((allowed,value,global_rank,sender_rank,shared_spread),dim=1).cpu().numpy()
            if common_audit:
                weights = weighted.cpu().numpy()
                valid = legal[:,0].cpu().numpy()
            patches = fixed.cpu().numpy()
            for row, (s,r) in enumerate(zip(send,receive,strict=True)):
                seen = np.repeat(patches != patches[r,-1],P,axis=-1)
                history_rank, pairs, n = localize_history(normal[start+row],seen,r,s,lag)
                is_legal, mass, all_rank, lag_rank, spread = numeric[row]
                record = dict(record=start+row,mask=ordinal,legal=bool(is_legal),
                    complete_lag_point=bool(seen[s,W-1-lag]),history_pairs=pairs,history_candidates=n,
                    history_rank=history_rank,attention_mass=mass,attention_rank=all_rank if is_legal else None,
                    attention_same_sender_lag_rank=lag_rank if is_legal else None,shared_context_spread=spread)
                if common_audit:
                    candidate = (s,lag)
                    history = localize_history(normal[start+row],seen,r,s,lag,scores=True)
                    all_weights = {(c,l): float(weights[row,j])
                                   for j,(c,l) in enumerate(itertools.product(range(a.shape[-1]),LAGS))
                                   if c != r and valid[row,j]}
                    common = history.keys() & all_weights.keys()
                    within_sender = {k for k in common if k[0] == s}
                    def rank(values, keys):
                        if candidate not in keys:
                            return None
                        reference = values[candidate]
                        return 1+sum(values[k]>reference for k in keys)+.5*sum(
                            values[k]==reference for k in keys if k!=candidate)
                    record.update(legal_nonself=len(all_weights), common_candidates=len(common),
                        sender_common_candidates=len(within_sender),
                        attention_legal_nonself_rank=rank(all_weights,all_weights),
                        attention_sender_legal_rank=rank(all_weights,{k for k in all_weights if k[0]==s}),
                        history_common_rank=rank(history,common),
                        attention_common_rank=rank(all_weights,common),
                        history_sender_common_rank=rank(history,within_sender),
                        attention_sender_common_rank=rank(all_weights,within_sender))
                rows.append(record)
    return rows


def run(shard, analytic_only=False):
    from .data import digest, write
    from .engine import configure, load
    from .range_confirmation import ConfirmationRun
    from .range_u_repeat import RepeatRun
    from ..native_fraction.receiver_probe import generate

    configure(2025)
    root = ROOT / ("analytic" if analytic_only else str(shard))
    root.mkdir(parents=True, exist_ok=True)
    models = [(s,a) for s in SEEDS for a in ARMS] + [(0,"amplitude"),(0,"normal_reference")]
    models = [item for idx,item in enumerate(models) if idx%4==shard]
    if analytic_only:
        models = [(0,"normal_reference")]
    all_inputs = {(b,l,n):inputs(b,l,n) for b in range(2) for l,n in CONDITIONS}
    manifest, scores, diagnostics = {}, [], []
    for seed, arm in models:
        model = None
        if seed:
            run = RepeatRun(seed) if arm=="group_mean" else ConfirmationRun(seed)
            if seed==2025 and arm!="group_mean":
                from .range_restoration import RUN
                run = RUN
            path = run.checkpoint(arm,"Z")
            manifest[f"{seed}/{arm}"] = digest(path)
            model,_ = load(path)
            model.eval()
        for (b,lag,noise),(x,perm,early,late) in all_inputs.items():
            receiver = (perm==4).argmax(-1)
            bank = BANKS[b][0]
            for k,cell in enumerate(CELLS):
                current = x[k]
                bypass = None
                if arm=="amplitude":
                    values = np.abs(current[:,-1])
                    system = values.astype("float64").mean(1)
                elif arm=="normal_reference":
                    # Independent calibration needs its own generation metadata.
                    map_ = perm if k<4 else np.asarray([normal_permutation(CLEAN[b]+j,lag,noise) for j in range(RECORDS)])
                    values = normal_error(current,map_,lag)
                    system = values.astype("float64").mean(1)
                else:
                    which = torch.as_tensor(receiver,device="cuda")
                    batches = [score(model,torch.as_tensor(current[j:j+16],device="cuda"),
                                     which[j:j+16],arm=="C" and k<4) for j in range(0,len(current),16)]
                    values = np.concatenate([a for a,_,_ in batches])
                    system = np.concatenate([a for _,a,_ in batches])
                    if batches[0][2] is not None:
                        bypass = np.concatenate([a for _,_,a in batches])
                for j,row in enumerate(values):
                    scores.append(dict(seed=seed,arm=arm,bank=bank,lag=lag,noise=noise,record=j,cell=cell,
                        receiver=int(receiver[j]),sender=int((perm[j]==0).argmax()),system=float(system[j]),early_endpoint=early,
                        late_endpoint=late, **{f"s{c}":float(v) for c,v in enumerate(row)},
                        **(dict(bypass_receiver=float(bypass[j,0]),read_prediction_abs=float(bypass[j,1])) if bypass is not None else {})))
            if arm=="C":
                clean = np.stack([generate(BANKS[b][1]+j,lag,noise,n=384)[0][-W:] for j in range(RECORDS)])
                diagnostics.extend(dict(seed=seed,bank=bank,lag=lag,noise=noise,**row)
                                   for row in locate(model,clean,perm,lag))
        print(seed,arm,"complete",flush=True)
    compression = {"method":"gzip","mtime":0}
    pd.DataFrame(scores).to_csv(root/"scores.csv.gz",index=False,compression=compression)
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(root/"localization.csv.gz",index=False,compression=compression)
    write(root/"receipt.json",dict(shard=shard,weights=manifest,
          inputs={str(k):hashlib.sha256(v[0].tobytes()).hexdigest() for k,v in all_inputs.items()},
          scores=len(scores),localization=len(diagnostics),mask_pairs=5,tolerance=TOL))


def audit_localization():
    from .engine import configure, load
    from .range_confirmation import ConfirmationRun
    from .range_restoration import RUN
    from ..native_fraction.receiver_probe import generate

    configure(2025)
    rows = []
    for seed in SEEDS:
        run = RUN if seed == 2025 else ConfirmationRun(seed)
        model,_ = load(run.checkpoint("C","Z"))
        model.eval()
        for bank, base, _ in BANKS:
            for lag,noise in CONDITIONS:
                clean = np.stack([generate(base+j,lag,noise,n=384)[0][-W:] for j in range(RECORDS)])
                perm = np.stack([normal_permutation(base+j,lag,noise) for j in range(RECORDS)])
                rows.extend(dict(seed=seed,bank=bank,lag=lag,noise=noise,**row)
                            for row in locate(model,clean,perm,lag,common_audit=True))
    root = ROOT / "common_candidates"
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root/"records.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard",type=int,default=0,choices=range(4))
    parser.add_argument("--analytic-only",action="store_true")
    parser.add_argument("--common-candidates",action="store_true")
    args = parser.parse_args()
    if args.common_candidates:
        audit_localization()
    else:
        run(args.shard, args.analytic_only)
