"""Exact cached conditionals with live operating-state, lag and level updates."""

import math
from functools import lru_cache
import numpy as np
import torch
from .operating_state import parent
from . import coherent_cache
from .train import batches
from .revision_tail import groups


# Storage order follows extract(); the final three fields define Q at a changed mean.
FIELD_WIDTHS = (4, 16, 5, 16, 4, 4, 1, 5, 1, 5, 25)


def source_energy(cache, *, without_peer=False):
    if cache.shape[-1] in (
        coherent_cache.WIDTH,
        coherent_cache.INCREMENT_WIDTH,
        coherent_cache.ENVELOPE_WIDTH,
    ):
        return coherent_cache.evaluate(
            cache,
            cache.new_zeros(44 if cache.size(-1) != coherent_cache.WIDTH else 36),
            without_peer=without_peer,
        )
    *_, coeff, q, cross, gram = cache.split(FIELD_WIDTHS, -1)
    if not without_peer:
        return q[..., 0]
    delta = -coeff[..., 1:]
    shape_gram = gram.unflatten(-1, (5, 5))[..., 1:, 1:]
    return (
        q[..., 0]
        - 2 * (delta * cross[..., 1:]).sum(-1)
        + (delta[..., None, :] @ shape_gram @ delta[..., None])[..., 0, 0]
    ).clamp_min(0)


def theta(w):
    return w[:20].reshape(4, 5), w[20:]


@torch.no_grad()
def extract(m, x, *, with_dc=False):
    if hasattr(m, "version"):
        return coherent_cache.extract(m, x)
    features, dyn, v, p, order = m.components(x)
    scene, role, lv, load, bias, mask, gain = features
    coeff = m.coefficients(features)
    y = x[:, 64:].transpose(1, 2)
    design = torch.cat((torch.ones_like(v[:, :, :1]), v), -2)
    mu = dyn + (coeff[..., None] * design).sum(-2)
    r = y - mu
    pd = p @ design.mT
    q0 = (r[..., None, :] @ p @ r[..., None])[..., 0]
    cross = (r[..., None, :] @ pd).squeeze(-2)
    gram = design @ pd
    cache = torch.cat(
        (
            scene[:, None].expand(-1, y.shape[1], -1) if scene.ndim == 2 else scene,
            role,
            lv,
            load.flatten(-2),
            bias,
            mask,
            gain[..., None],
            coeff,
            q0,
            cross,
            gram.flatten(-2),
        ),
        -1,
    ).contiguous()
    if with_dc:
        dc = (coeff[..., 1:] * v.mean(-1)).sum(-1)
        no_dc = (
            q0[..., 0] + 2 * dc * cross[..., 0] + dc.square() * gram[..., 0, 0]
        ).clamp_min(0)
        return cache, no_dc
    return cache


def evaluate(cache, w, details=False):
    if cache.shape[-1] in (
        coherent_cache.WIDTH,
        coherent_cache.INCREMENT_WIDTH,
        coherent_cache.ENVELOPE_WIDTH,
    ):
        return coherent_cache.evaluate(cache, w, details)
    scene, role, lv, load, bias, mask, gain, coeff0, q0, cross, gram = cache.split(
        FIELD_WIDTHS, -1
    )
    sw, rw = theta(w)
    state = scene + (scene @ sw[:, :4].T + sw[:, 4]).tanh()
    level = lv[..., 0] + (lv[..., 1:] * state).sum(-1)
    logits = bias + (load.unflatten(-1, (4, 4)) * state[..., None, :]).sum(-1)
    alpha = logits.masked_fill(mask == 0, -1e4).softmax(-1) * mask
    g = 2 * (gain[..., 0] + role @ rw).tanh()
    coeff = torch.cat((level[..., None], g[..., None] * alpha), -1)
    delta = coeff - coeff0
    q = (
        q0[..., 0]
        - 2 * (delta * cross).sum(-1)
        + (delta[..., None, :] @ gram.unflatten(-1, (5, 5)) @ delta[..., None])[
            ..., 0, 0
        ]
    ).clamp_min(0)
    return (q, level, alpha, g) if details else q


def score(q, scale):
    k = math.ceil(math.sqrt(q.shape[-1]))
    return (q / 8).log1p().topk(k, dim=-1).values.mean(-1) / scale


@lru_cache(24)
@torch.no_grad()
def calibration(arm, seed, init):
    m, _ = parent(arm, seed, init)
    rng = np.random.default_rng(34027)
    rows = []
    for _ in range(32):
        for x in batches(groups("source")["fit"], rng, 32):
            f = extract(m, x)
            q = source_energy(f)
            ix = torch.as_tensor(
                rng.integers(x.shape[-1], size=(len(x), 32)), device=x.device
            )
            rows.append((q.gather(1, ix) / 8).log1p().flatten())
    return max(1e-6, float(torch.quantile(torch.cat(rows), 0.95)))


@lru_cache(6)
@torch.no_grad()
def replay(seed, init, arm="adaptive"):
    m, _ = parent(arm, seed, init)
    rng = np.random.default_rng(88013)
    banks = [[], []]
    for _ in range(8):
        for i, x in enumerate(batches(groups("source")["fit"], rng, 32)):
            banks[i].append(extract(m, x))
    return [torch.cat(v) for v in banks]


def check(seed, init, arm="adaptive"):
    if arm.startswith(("coherent_", "increment_", "envelope_")):
        return coherent_cache.check(seed, init, arm)
    m, sha = parent(arm, seed, init)
    x = next(batches(groups("source")["select"], np.random.default_rng(8021), 8))
    f = extract(m, x).double()
    with torch.no_grad():
        features, d, v, p, order = m.components(x)
        y = x[:, 64:].transpose(1, 2)
    err = []
    for shift in (0, 0.045):
        w = torch.full(
            (36,), shift, device=x.device, dtype=torch.float64, requires_grad=True
        )
        sw, rw = theta(w)
        features = tuple(t.double() if t.dtype != torch.bool else t for t in features)
        c = m.coefficients(features, sw, rw)
        r = y - (d + c[..., :1] + (c[..., 1:, None] * v).sum(-2))
        direct = (r[..., None, :] @ p.double() @ r[..., None])[..., 0, 0]
        sc = score(direct, 1)
        grad = torch.autograd.grad(sc.mean(), w)[0]
        sc2 = score(evaluate(f, w), 1)
        grad2 = torch.autograd.grad(sc2.mean(), w)[0]
        a = float((sc - sc2).abs().max().detach())
        b = float((grad - grad2).abs().max())
        assert a < 0.001 and b < 0.001, (a, b)
        err.append([shift, a, b])
    return dict(parent=sha, errors=err)


def train(feat, plans, seed, init, mode, scale, arm="adaptive"):
    """Capture one exact Adam update; indices and schedule values change every replay."""
    is_u = mode in ("U", "replay", "ordinary32", "fixed_state")
    sequence = plans["u" if is_u else "copy"]
    steps = len(sequence)
    assert steps == (2000 if is_u else 240)
    if mode == "ordinary32":
        sequence = np.concatenate((sequence, np.roll(sequence, -1, axis=0)), 1)
    rng = np.random.default_rng(90127)
    banks = replay(seed, init, arm)
    sets = [torch.as_tensor(sequence, device="cuda")]
    if mode != "ordinary32":
        ix = np.stack(
            [[rng.integers(len(bank), size=8) for bank in banks] for _ in sequence]
        )
        sets.extend(torch.as_tensor(ix[:, j], device="cuda") for j in range(2))
    if mode == "F":
        sets.extend(
            torch.as_tensor(plans[k], device="cuda") for k in ("positive", "negative")
        )
        weights = torch.as_tensor(plans["weights"], dtype=torch.float32, device="cuda")
    w = torch.zeros(
        44 if arm.startswith(("increment_", "envelope_")) else 36,
        device="cuda",
        requires_grad=True,
    )
    first = torch.zeros_like(w)
    second = first.clone()
    enabled = torch.ones_like(w)
    if mode == "fixed_state":
        enabled[:20] = 0
    ids = [v[0].clone() for v in sets]
    t = np.arange(1, steps + 1)
    schedule = torch.as_tensor(
        np.stack(
            [
                0.003 * np.minimum(1, t / (steps // 10)) / (1 - 0.9**t),
                np.sqrt(1 - 0.999**t),
            ],
            1,
        ),
        device="cuda",
        dtype=torch.float32,
    )
    lr = schedule[0].clone()

    def likelihood(batch, robust):
        if arm.startswith(("coherent_", "increment_", "envelope_")):
            q, ld = coherent_cache.evaluate(batch, w, density=True)
        else:
            q, ld = evaluate(batch, w), 0
        energy = 12 * (q / 4).log1p() if robust else q
        return (energy - ld).mean() / 16

    def step():
        loss = likelihood(feat[ids[0]], mode in ("U", "fixed_state"))
        if mode != "ordinary32":
            for j, bank in enumerate(banks):
                loss = loss + likelihood(bank[ids[1 + j]], False) / 2
        if mode == "F":
            po, ne = [score(evaluate(feat[i], w), scale) for i in ids[-2:]]
            loss = (
                loss
                + (torch.nn.functional.softplus(1 + ne - po) * weights).sum()
                / weights.sum()
            )
        g = torch.autograd.grad(loss, w)[0] * enabled
        with torch.no_grad():
            first.mul_(0.9).add_(g, alpha=0.1)
            second.mul_(0.999).addcmul_(g, g, value=0.001)
            w.sub_(lr[0] * first / (second.sqrt() / lr[1] + 1e-8))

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
        first.zero_()
        second.zero_()
    for i in range(steps):
        for dest, src in zip(ids, sets):
            dest.copy_(src[i])
        lr.copy_(schedule[i])
        graph.replay()
    assert torch.isfinite(w).all()
    if mode == "fixed_state":
        assert w[:20].abs().max() == 0
    return w.detach().clone()
