"""Composite innovations and exact cached conditional-decoder optimization."""

from functools import lru_cache
import numpy as np
import torch
from scipy.special import expit
from .receiver_model import parent
from .revision_tail import groups, reference
from .train import batches
from .reference_model import NormalReference, initialize


class NormalInterval(torch.nn.Module):
    """Only the two fitted reference buffers are needed for persistence."""

    normal_mean = NormalReference.normal_mean
    anchor = True

    def __init__(self):
        super().__init__()
        self.register_buffer("cuts", torch.zeros(3))
        self.register_buffer("bounds", torch.zeros(4, 2))


@lru_cache(4)
def simple(domain):
    data = groups(domain)
    m = NormalInterval().cuda()
    initialize(m, data["fit"])
    rng = np.random.default_rng(77937)
    sums = np.zeros(4)
    counts = np.zeros(4)
    for _ in range(32):
        for x in batches(data["fit"], rng, 32):
            h, y = x.transpose(1, 2).split((64, 8), -1)
            mu = m.normal_mean(h, h[..., -1:])
            bins = torch.bucketize(
                ((h.var(-1, correction=0) + 0.01).log() / 2).contiguous(), m.cuts
            )
            err = (y - mu).square().mean(-1)
            for k in range(4):
                vals = err[bins == k]
                if vals.numel():
                    sums[k] += vals.mean().item()
                    counts[k] += 1
    return m, torch.tensor(
        np.maximum(sums / np.maximum(counts, 1), 1e-6), device="cuda", dtype=torch.float
    )


@torch.no_grad()
def extract(x, v, seed, domain, init):
    h, y = x.transpose(1, 2).split([64, 8], -1)
    if v == "simple":
        m, var = simple(domain)
        ls = (h.var(-1, correction=0) + 0.01).log() / 2
        mu = m.normal_mean(h, h[..., -1:])
        q = (y - mu).square().sum(-1) / var[torch.bucketize(ls.contiguous(), m.cuts)]
        return torch.stack([q, q * 0, q * 0, q * 0, ls], -1).cpu().numpy()
    m, _ = parent(v, seed, domain, init)
    base, s, p, _, phi, d, lim, *_ = m.parts(x)
    r = (y - base) / s
    design = torch.stack([d, torch.ones_like(d)], -1)
    pd = p @ design
    cross = (r[..., None, :] @ pd).squeeze(-2)
    gram = design.mT @ pd
    q = (r[..., None, :] @ p @ r[..., None]).squeeze(-1)
    return (
        torch.cat([q, cross, gram.flatten(-2), s.log(), d.mean(-1, True), lim, phi], -1)
        .cpu()
        .numpy()
    )


def params(v, seed, domain, init):
    return (
        parent(v, seed, domain, init)[0]
        .mean_map.weight.detach()
        .cpu()
        .numpy()
        .T.astype(float)
    )


def energy(f, w):
    phi = f[..., 11:]
    gain = 2 * np.tanh(phi @ w)
    u, b = np.moveaxis(gain, -1, 0)
    r = f[..., 8]
    dc = u * r + b
    # Preserve the source constraint while varying the actual learned conditional decoder.
    beta = np.stack([u, np.clip(dc, f[..., 9], f[..., 10]) - u * r], -1)
    g = f[..., 3:7].reshape(*u.shape, 2, 2)
    grad = (g @ beta[..., None])[..., 0] - f[..., 1:3]
    q = np.maximum(f[..., 0] + ((grad - f[..., 1:3]) * beta).sum(-1), 0)
    active = (dc > f[..., 9]) & (dc < f[..., 10])
    dg = (
        2
        * np.stack(
            [grad[..., 0] - grad[..., 1] * r * (~active), grad[..., 1] * active], -1
        )
        * (2 - gain * gain / 2)
    )
    return q, dg, phi


def stats(f, w):
    if w is None:
        return f
    q, _, _ = energy(f, w)
    return np.stack([q, q * 0, q * 0, q * 0, f[..., 7]], -1)


@lru_cache(32)
def calibrate(v, seed, domain, init):
    rng = np.random.default_rng(34027)
    rows = []
    w = None if v == "simple" else params(v, seed, domain, init)
    for _ in range(32):
        for x in batches(groups(domain)["fit"], rng, 32):
            z = stats(extract(x, v, seed, domain, init), w)
            idx = rng.integers(z.shape[1], size=(len(z), 32))
            rows.append(np.take_along_axis(z, idx[..., None], axis=1))
    return reference(np.concatenate(rows))


def rank(f, w, ref):
    q, dg, phi = energy(f, w)
    div = np.maximum(
        np.asarray(ref["scales"])[:, [0, 2]].sum(1)[
            np.searchsorted(ref["cuts"], f[..., 7], side="right")
        ],
        1e-6,
    )
    e = np.log1p(q / 8) / div
    k = int(np.ceil(np.sqrt(e.shape[1])))
    ix = np.argsort(-e, kind="stable", axis=1)[:, :k]
    rows = np.arange(len(ix))[:, None]
    return e[rows, ix].mean(-1), np.einsum(
        "bki,bkj->bij", phi[rows, ix], (dg / ((8 + q) * div)[..., None])[rows, ix]
    ) / k


def grad(f, w, robust):
    q, dg, phi = energy(f, w)
    factor = 12 / (4 + q) if robust else np.ones_like(q)
    return np.einsum("bci,bcj->ij", phi, dg * factor[..., None]) / (16 * q.size)


def update(feat, plans, banks, mode, start, ref):
    w = start.copy()
    m = np.zeros_like(w)
    s = np.zeros_like(w)
    rng = np.random.default_rng(90127)
    seq = plans["u" if mode in ("ordinary", "ordinary32", "replay", "U") else "copy"]
    for i, ix in enumerate(seq):
        if mode == "ordinary32":
            ix = np.concatenate([ix, seq[(i + 1) % len(seq)]])
        g = grad(feat[ix], w, mode == "U")
        if mode not in ("ordinary", "ordinary32"):
            for src in banks:
                g += grad(src[rng.integers(len(src), size=8)], w, False) / len(banks)
        if mode == "F":
            pos, dp = rank(feat[plans["positive"][i]], w, ref)
            neg, dn = rank(feat[plans["negative"][i]], w, ref)
            g += np.einsum(
                "b,bij->ij",
                plans["weights"] / plans["weights"].sum() * expit(1 + neg - pos),
                dn - dp,
            )
        m = 0.9 * m + 0.1 * g
        s = 0.999 * s + 0.001 * g * g
        j = i + 1
        w -= (
            0.003
            * min(1, j / (len(seq) // 10))
            * m
            / (1 - 0.9**j)
            / (np.sqrt(s / (1 - 0.999**j)) + 1e-8)
        )
    assert np.isfinite(w).all()
    return w
