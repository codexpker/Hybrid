"""Matched within-quartet supervision. Columns are EE, LL, EL, LE."""

import torch
from torch.nn import functional as F


def margins(scores):
    diagonal, crossed = scores.split(2, -1)
    return crossed.unsqueeze(-1) - diagonal.unsqueeze(-2)


def delta(scores):
    return (scores[..., 2:] - scores[..., :2]).mean(-1)


def loss(scores, scale, arm):
    if arm == "Pair":
        return F.softplus(1 - margins(scores) / scale).mean((-2, -1))
    if arm == "Interaction":
        return F.softplus(1 - delta(scores) / scale)
    raise ValueError(arm)


def additive_check():
    """A shared differentiable channel function on arbitrary deterministic inputs."""
    rng = torch.Generator().manual_seed(5204)
    a, b = torch.randn(2, 3, 7, 19, dtype=torch.double, generator=rng)
    x = torch.stack(
        [a, b, torch.cat([a[:, :5], b[:, 5:]], 1), torch.cat([b[:, :5], a[:, 5:]], 1)],
        1,
    )
    w = torch.randn(19, dtype=torch.double, generator=rng, requires_grad=True)
    s = torch.tanh(x @ w).square().mean(-1)
    d = delta(s)
    g = torch.autograd.grad(d.sum(), w, retain_graph=True)[0]
    lp, li = [loss(s, 0.5, arm) for arm in ("Pair", "Interaction")]
    pg = torch.autograd.grad(lp.mean(), w)[0]
    assert (lp >= li - 1e-14).all() and pg.norm() > 0
    assert d.abs().max() < 1e-14 and g.norm() < 1e-14
    return dict(
        max_D=d.detach().abs().max().item(),
        max_grad=g.abs().max().item(),
        pair_grad=pg.norm().item(),
        jensen_gap=(lp - li).detach().mean().item(),
    )
