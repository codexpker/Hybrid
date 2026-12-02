"""Exact frozen-encoder features for learning receiver means and sender-lag preferences."""

from functools import lru_cache
import numpy as np
import torch
from .anchored_model import visible_weights, parent
from .anchored_cross import fit_refs
from .revision_tail import groups
from .train import batches


def start(m):
    return torch.cat((m.mean_map.weight.flatten(), m.output_bias, m.lag_bias)).detach()


@torch.no_grad()
def collect(m, x):
    f = m.fields(x)
    base, s, d, logits, valid, _, bounds, shape, var, ls, _, ctx, _ = f
    y = x[:, 64:].transpose(1, 2)
    return torch.cat(
        (
            (y - base) / s,
            d.flatten(-2),
            logits,
            valid.float().flatten(-2),
            ctx,
            (bounds - base.mean(-1, True)) / s,
            shape.flatten(-2) * (s.square() / var[..., None]),
            ls[..., None],
        ),
        -1,
    ).contiguous()


def compute(f, w):
    r, d, logits, valid, ctx, lim, prec, ls = f.split((8, 32, 4, 32, 16, 2, 64, 1), -1)
    d = d.unflatten(-1, (4, 8))
    a = visible_weights(logits, w[-4:], valid.unflatten(-1, (4, 8)).bool())
    u, b = (2 * (ctx @ w[:32].reshape(2, 16).T + w[32:34]).tanh()).split(1, -1)
    change = u * (a * d).sum(-2)
    dc = change.mean(-1, True)
    err = r - (change - dc + (dc + b).clamp(lim[..., :1], lim[..., 1:]))
    q = (err.unsqueeze(-2) @ prec.unflatten(-1, (8, 8)) @ err.unsqueeze(-1))[
        ..., 0, 0
    ].clamp_min(0)
    return q, ls[..., 0]


@lru_cache(32)
def calibration(arm, seed, init):
    m, _ = parent(arm, seed, init=init)
    from .anchored_checks import diagnostic

    with torch.no_grad():
        return fit_refs(lambda w: {"k": (diagnostic(m, w)[0],)}, ["k"])["k"]


def score(q, ls, ref):
    cuts, div = ref
    v = q.div(8).log1p() / div[torch.bucketize(ls.contiguous(), cuts, right=True)]
    return v.topk(int(np.ceil(np.sqrt(v.shape[1])))).values.mean(1)


def tref(ref):
    return tuple(
        torch.as_tensor(x, device="cuda", dtype=torch.float64)
        for x in [
            ref["cuts"],
            np.maximum(np.asarray(ref["scales"])[:, [0, 2]].sum(1), 1e-6),
        ]
    )


@lru_cache(4)
def replay(arm, seed, init):
    m, _ = parent(arm, seed, init=init)
    src = [[], []]
    rng = np.random.default_rng(88013)
    for _ in range(8):
        for i, x in enumerate(batches(groups("source")["fit"], rng, 32)):
            src[i].append(collect(m, x))
    return [torch.cat(a) for a in src]


def adapt(feat, plan, src, mode, origin, ref):
    seq = plan["copy" if mode in ("F", "normal_support") else "u"]
    if mode == "ordinary":
        seq = np.concatenate([seq, np.roll(seq, -1, axis=0)], axis=1)
    steps = len(seq)
    rng = np.random.default_rng(90127)

    def index(a):
        return torch.as_tensor(np.asarray(a), device=feat.device, dtype=torch.long)

    target = index(seq)
    source_ids = [[], []]
    for _ in range(steps):
        for j, bank in enumerate(src):
            source_ids[j].append(rng.integers(len(bank), size=8))
    source_ids = list(map(index, source_ids))
    fmode = mode == "F"
    if fmode:
        pos, neg = map(index, (plan["positive"], plan["negative"]))
        event_w = torch.as_tensor(
            plan["weights"] / plan["weights"].sum(), device=feat.device
        )
    w = origin.clone().requires_grad_()
    # CUDA graph captures a single optimizer step. All exposure indices and Adam factors
    # are prepared once; the graph counter advances exactly once per optimizer step.
    tick = index([0])
    mt = torch.zeros_like(w)
    vt = torch.zeros_like(w)
    t = np.arange(1, steps + 1)
    factors = torch.as_tensor(
        np.column_stack(
            [
                0.003 * np.minimum(1, t / (steps // 10)) / (1 - 0.9**t),
                np.sqrt(1 - 0.999**t),
            ]
        ),
        device=feat.device,
        dtype=w.dtype,
    )

    def batch(f, ix):
        return f.index_select(0, ix.index_select(0, tick).flatten())

    def step():
        q, _ = compute(batch(feat, target), w)
        loss = (12 * torch.log1p(q / 4) if mode == "U" else q).mean() / 16
        if mode != "ordinary":
            for f, ix in zip(src, source_ids):
                loss = loss + compute(batch(f, ix), w)[0].mean() / 32
        if fmode:
            sp = score(*compute(batch(feat, pos), w), ref)
            sn = score(*compute(batch(feat, neg), w), ref)
            loss = loss + (torch.nn.functional.softplus(1 + sn - sp) * event_w).sum()
        grad = torch.autograd.grad(loss, w)[0]
        with torch.no_grad():
            mt.mul_(0.9).add_(grad, alpha=0.1)
            vt.mul_(0.999).addcmul_(grad, grad, value=0.001)
            a, b = factors.index_select(0, tick)[0].unbind()
            w.sub_(a * mt / (vt.sqrt() / b + 1e-8))
            tick.add_(1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    with torch.no_grad():
        w.copy_(origin)
        mt.zero_()
        vt.zero_()
        tick.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for _ in range(steps):
        graph.replay()
    assert tick.item() == steps and torch.isfinite(w).all()
    return w.detach()
