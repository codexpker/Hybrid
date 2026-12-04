"""Frozen protected structural prediction. Normal innovation likelihood is the only readout."""

import json
import math
import sys
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .evidence_parts import OUT
from .joint_trajectory import LOG2PI, SEEDS, sender, shift4
from .protected_eval import parent
from .revision_tail import groups
from .train import ROOT, batches, digest, write


@torch.no_grad()
def sufficient(model, x):
    b, center, _, ix, g, p, ld, desc = model.structure(x)
    e = x[:, 64:].mT - center - g[..., None] * shift4(sender(x[:, 64:].mT - b, ix))
    q = (e.unsqueeze(-2) @ p @ e.unsqueeze(-1))[..., 0, 0]
    logs, lp = model.noise(desc)
    dims = torch.full_like(lp, 8 * x.shape[-1])
    return torch.stack(
        (
            (q[..., None] * logs.exp()).sum(1),
            (ld[..., None] + 8 * logs).sum(1),
            lp,
            dims,
        ),
        -1,
    )


def score(f, w):
    energy, det, prior, d = f.unbind(-1)
    # Two component precision multipliers, one identifiable prior log-odds shift.
    a = math.log(2) * w[:2].tanh()
    lp = (prior + torch.stack((w[2], -w[2])) / 2).log_softmax(-1)
    return (
        -(lp - 0.5 * (energy * a.exp() - det - d * a + d * LOG2PI)).logsumexp(-1)
        / d[:, 0]
    )


def influence(s, b, scale):
    z = (s - b).clamp_min(0) / scale
    return (1 + z).reciprocal()


def robust(s, b, scale):
    z = (s - b).clamp_min(0)
    return s - z + scale * torch.log1p(z / scale)


@lru_cache(6)
@torch.no_grad()
def source(seed, init):
    model, _ = parent("protected", seed, init)
    rng = np.random.default_rng(88013)
    banks = [[], []]
    for _ in range(8):
        for j, x in enumerate(batches(groups("source")["fit"], rng, 32)):
            banks[j].append(sufficient(model, x))
    banks = [torch.cat(v) for v in banks]
    s = score(torch.cat(banks), torch.zeros(3, device="cuda"))
    b = s.quantile(0.9)
    scale = (1.4826 * (s - s.median()).abs().median()).clamp_min(1e-5)
    return banks, b, scale


def gradient_audit(f, w, b, scale, mode, t, readout=score):
    # Per-window derivatives of the implemented loss on actual scheduled windows.
    def single(ww, ff):
        return readout(ff.unsqueeze(0), ww)[0]

    grad = torch.func.vmap(torch.func.grad(single), in_dims=(None, 0))(w.detach(), f)
    s = readout(f, w.detach())
    weight = influence(s, b, scale) if mode == "U" else torch.ones_like(s)
    norm = grad.norm(dim=1)
    weighted = grad * weight[:, None]
    order = torch.argsort(s)
    tail = order[-max(1, len(order) // 4) :]
    return dict(
        step=t,
        target_n=len(s),
        s_mean=float(s.mean()),
        weight_min=float(weight.min()),
        weight_median=float(weight.median()),
        weight_mean=float(weight.mean()),
        weight_max=float(weight.max()),
        effective_n=float(weight.sum().square() / weight.square().sum()),
        unweighted_gradient_norm=float(grad.mean(0).norm()),
        weighted_gradient_norm=float(weighted.mean(0).norm()),
        upper_quartile_raw_grad_mass=float(
            norm[tail].sum() / norm.sum().clamp_min(1e-12)
        ),
        upper_quartile_weighted_grad_mass=float(
            weighted[tail].norm(dim=1).sum()
            / weighted.norm(dim=1).sum().clamp_min(1e-12)
        ),
    )


def update(
    f,
    plan,
    seed,
    init,
    mode,
    *,
    source_pack=None,
    readout=score,
    rank_readout=None,
    parameters=3,
    regularizer=None,
    path=None,
):
    banks, b, scale = source(seed, init) if source_pack is None else source_pack
    is_u = mode in ("U", "replay")
    seq = plan["u" if is_u else "copy"]
    n = len(seq)
    assert n == (2000 if is_u else 240)
    rng = np.random.default_rng(90127)
    draws = np.stack([[rng.integers(len(bank), size=8) for bank in banks] for _ in seq])
    seqs = [seq, draws[:, 0], draws[:, 1]]
    if mode == "F":
        seqs += [plan["positive"], plan["negative"]]
        weights = torch.as_tensor(plan["weights"], device="cuda", dtype=torch.float32)
    ids = [torch.as_tensor(a, device="cuda") for a in seqs]
    slots = [a[0].clone() for a in ids]
    w = torch.zeros(parameters, device="cuda", requires_grad=True)
    m = torch.zeros_like(w)
    v = torch.zeros_like(w)
    i = np.arange(1, n + 1)
    schedule = torch.as_tensor(
        np.stack(
            [
                0.003 * np.minimum(1, i / (n // 10)) / (1 - 0.9**i),
                np.sqrt(1 - 0.999**i),
            ],
            1,
        ),
        dtype=w.dtype,
        device="cuda",
    )
    rate = schedule[0].clone()

    def step():
        s = readout(f[slots[0]], w)
        loss = (robust(s, b, scale) if mode == "U" else s).mean() + (
            0.01 * w.square().mean() if regularizer is None else regularizer(w)
        )
        for j, bank in enumerate(banks):
            loss = loss + 0.5 * readout(bank[slots[j + 1]], w).mean()
        if mode == "F":
            rank = readout if rank_readout is None else rank_readout
            diff = rank(f[slots[3]], w) - rank(f[slots[4]], w)
            loss = loss + (F.softplus(1 - diff / scale) * weights).sum() / weights.sum()
        grad = torch.autograd.grad(loss, w)[0]
        with torch.no_grad():
            m.mul_(0.9).add_(grad, alpha=0.1)
            v.mul_(0.999).addcmul_(grad, grad, value=0.001)
            w.sub_(rate[0] * m / (v.sqrt() / rate[1] + 1e-8))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    with torch.no_grad():
        w.zero_()
        m.zero_()
        v.zero_()
    trace = []
    for i in range(n):
        for slot, arr in zip(slots, ids):
            slot.copy_(arr[i])
        rate.copy_(schedule[i])
        if path is not None:
            path[i].copy_(w.detach())
        elif is_u and (i % 100 == 0 or i == n - 1):
            trace.append(gradient_audit(f[slots[0]], w, b, scale, mode, i + 1, readout))
        graph.replay()
    assert torch.isfinite(w).all()
    return w.detach().clone(), trace


def run(inp, seed, init):
    ident = json.loads((inp / "identity.json").read_text())
    if init == "random" and not ident["eligible"]:
        return
    dest = OUT / "banks" / inp.name / f"normal_{seed}_{init}"
    started = time.monotonic()
    model, sha = parent("protected", seed, init)
    if (dest / "receipt.json").exists():
        saved = json.loads((dest / "receipt.json").read_text())
        assert saved["parent"] == sha and saved["input"] == ident
        assert saved["bank"] == digest(dest / "scores.npz")
        return
    assert (
        digest(inp / "plan.npz") == ident["plan"]
        and digest(inp / "numeric.npy") == ident["numeric"]
    )
    data = torch.from_numpy(np.load(inp / "numeric.npy")).cuda()
    ofs = torch.arange(-71, 1, device="cuda")

    def features(ends):
        return torch.cat(
            [
                sufficient(
                    model,
                    data[
                        torch.as_tensor(
                            ends[j : j + 192] - ident["origin"], device="cuda"
                        )[:, None]
                        + ofs
                    ],
                )
                for j in range(0, len(ends), 192)
            ]
        )

    with np.load(inp / "plan.npz") as z:
        plan = dict(z)
    keys = (["u"] if init == "source" else []) + (
        ["copy", "positive", "negative"] if ident["eligible"] else []
    )
    ends = np.unique(np.concatenate([plan[k].ravel() for k in keys]))
    f = features(ends)
    for k in keys:
        plan[k] = np.searchsorted(ends, plan[k])
    modes = (
        (["U", "replay"] + (["F", "normal_support"] if ident["eligible"] else []))
        if init == "source"
        else ["F"]
    )
    states = {}
    audits = []
    for mode in modes:
        states[mode], trace = update(f, plan, seed, init, mode)
        audits.extend(dict(mode=mode, **v) for v in trace)
    train_time = time.monotonic() - started
    lo, hi = ident["panels"]["query"]
    fq = features(np.arange(lo, hi))
    arrays = {
        ("random_" if init == "random" else "") + mode + "_query": score(fq, w)
        .cpu()
        .numpy()
        for mode, w in states.items()
    }
    if init == "source":
        cmp = OUT / "components" / inp.name / str(seed)
        with np.load(cmp / "scores.npz") as raw:
            arrays["Z_public"] = raw["nll_public"]
            arrays["Z_query"] = raw["nll_query"]
            np.testing.assert_allclose(
                score(fq, torch.zeros(3, device="cuda")).cpu().numpy(),
                arrays["Z_query"],
                rtol=1e-4,
                atol=2e-5,
            )
    assert all(np.isfinite(v).all() for v in arrays.values())
    dest.mkdir(parents=True, exist_ok=True)
    if audits:
        pd.DataFrame(audits).to_csv(dest / "target_gradients.csv", index=False)
    np.savez_compressed(dest / "scores.npz", **arrays)
    _, b, scale = source(seed, init)
    write(
        dest / "receipt.json",
        dict(
            task=inp.name,
            parent=sha,
            input=ident,
            variant="normal_evidence",
            init=init,
            seed=seed,
            bank=digest(dest / "scores.npz"),
            seconds=time.monotonic() - started,
            prepare_and_update_seconds=train_time,
            source_q90=float(b),
            source_mad=float(scale),
            weights={k: v.tolist() for k, v in states.items()},
            steps={k: 2000 if k in ("U", "replay") else 240 for k in modes},
        ),
    )


if __name__ == "__main__":
    j, n = map(int, sys.argv[1:3])
    jobs = [
        (task, seed) for task in sorted((ROOT / "inputs").iterdir()) for seed in SEEDS
    ]
    for task, seed in jobs[j::n]:
        for init in ("source", "random"):
            run(task, seed, init)
