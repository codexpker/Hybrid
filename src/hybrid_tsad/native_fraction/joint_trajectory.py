"""Normalized mixture of physical-time structural Gaussian trajectories."""

import math
from pathlib import Path

import torch
from torch import nn
from torch_frft.dfrft_module import _get_dfrft_evecs, _dfrft_index
from .model import FractionalDensity

OUT = Path("results/joint_trajectory")
SEEDS = (2025, 2026, 2027)
ARMS = ("full", "time_encoding", "time_precision")
K = 2
EPS = 0.1
LOG2PI = math.log(2 * math.pi)


def sender(v, ix):
    # All trailing axes preserved. First two axes are record and receiver.
    return v[torch.arange(len(v), device=v.device)[:, None], ix]


def shift4(v):
    return torch.nn.functional.pad(v[..., :4], (4, 0))


def relation(h, lag):
    a, b = h[..., :-lag], h[..., lag:]
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    cov = b @ a.mT
    den = a.square().sum(-1) + 0.1
    corr = cov / (den[:, None] * (b.square().sum(-1) + 0.1)[:, :, None]).sqrt()
    corr = corr.masked_fill(torch.eye(h.shape[1], device=h.device, dtype=torch.bool), 0)
    ix = corr.abs().argmax(-1)
    val = corr.gather(-1, ix[..., None]).squeeze(-1)
    slope = cov.gather(-1, ix[..., None]).squeeze(-1) / den.gather(1, ix)
    return ix, val, slope.clamp(-4, 4) * val.abs()


class JointTrajectory(nn.Module):
    transform = FractionalDensity.transform

    def __init__(self, arm="full"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.register_buffer(
            "basis", _get_dfrft_evecs(8, approx_order=2, device="cpu").real.float()
        )
        self.register_buffer("modes", _dfrft_index(8).float())
        self.order = nn.Linear(4, 1)
        self.role = nn.Sequential(nn.Linear(20, 24), nn.LayerNorm(24), nn.SiLU())
        self.decoder = nn.Sequential(
            nn.Linear(51, 32), nn.SiLU(), nn.Linear(32, K * 30)
        )
        self.prior = nn.Linear(24, K)

    def law(self, h):
        """Only H is accepted. Returns means, structural gains and innovation precision."""
        level = h.mean(-1, keepdim=True)
        scale = (h.var(-1, correction=0, keepdim=True) + 0.01).sqrt()
        z = (h - level) / scale
        s = torch.cat(
            [
                level.asinh(),
                scale.log(),
                z[..., -8:].mean(-1, keepdim=True),
                z.diff().abs().mean(-1, keepdim=True),
            ],
            -1,
        )
        order = self.order(s.mean(1)).sigmoid()
        re, im = self.transform(order)
        patch = (z[..., -8:] + z[..., -32:].unflatten(-1, (8, 4)).mean(-1)) / 2
        rr, ii = (
            (patch, torch.zeros_like(patch))
            if self.arm == "time_encoding"
            else (patch @ re.mT, patch @ im.mT)
        )
        role = self.role(torch.cat([s, rr, ii], -1))
        pool = role.mean(1)
        peers = (role.sum(1, keepdim=True) - role) / max(1, h.shape[1] - 1)
        links = [relation(h, lag) for lag in (4, 8, 16)]
        features = torch.cat([role, peers, torch.stack([l[1] for l in links], -1)], -1)
        pred = self.decoder(features).unflatten(-1, (K, 30))
        # Source-learned level plus finite persistence; an observed plateau is not a certified mode.
        mu = (
            pred[..., :1]
            + pred[..., 1:2].sigmoid() * level.unsqueeze(2)
            + scale.unsqueeze(2) * pred[..., 2:10]
        )
        for j, lag in enumerate((4, 8, 16)):
            ix, _, slope = links[j]
            past = sender(h - level, ix)[..., -lag:][:, :, :8]
            past = torch.nn.functional.pad(past, (0, 8 - past.shape[-1]))
            mu = mu + slope[..., None, None] * pred[
                ..., 10 + j : 11 + j
            ].sigmoid() * past.unsqueeze(2)
        ix, _, slope = links[0]
        g = slope[..., None] * pred[..., 10].sigmoid()
        diag = (
            (0.08 + torch.nn.functional.softplus(pred[..., 13:21]) * scale.unsqueeze(2))
            .reciprocal()
            .square()
        )
        v = pred[..., 21:29].tanh()
        if self.arm != "time_precision":
            v = torch.einsum("bcmi,bij->bcmj", v, re)
        v = v * diag.sqrt() / math.sqrt(8)
        ld = diag.log().sum(-1) + torch.log1p((v.square() / diag).sum(-1))
        return mu, ix, g, diag, v, ld, self.prior(pool).log_softmax(-1)

    @staticmethod
    def inner(a, b, diag, v):
        return (a * b * diag).sum(-1) + (a * v).sum(-1) * (b * v).sum(-1)

    def features(self, x, law=None):
        """Exact quadratic sufficient statistics summed over variables for four mean/response adjustments per mode."""
        mu, ix, g, diag, v, ld, lp = law or self.law(x[:, :64].transpose(1, 2))
        y = x[:, 64:].transpose(1, 2)
        diff = y.unsqueeze(2) - mu
        transmitted = shift4(sender(diff, ix))
        e = diff - g[..., None] * transmitted
        # Adjust physical structural intercept, source level response, source shape response and lag gain.
        bases = torch.stack(
            [
                torch.ones_like(e),
                mu.mean(-1, keepdim=True).expand_as(e),
                mu - mu.mean(-1, keepdim=True),
                g[..., None] * transmitted,
            ],
            -2,
        )
        q = self.inner(e, e, diag, v).sum(1)
        cross = self.inner(
            e.unsqueeze(-2), bases, diag.unsqueeze(-2), v.unsqueeze(-2)
        ).sum(1)
        weighted = bases * diag.unsqueeze(-2)
        projection = (bases * v.unsqueeze(-2)).sum(-1)
        gram = (
            weighted @ bases.mT + projection.unsqueeze(-1) * projection.unsqueeze(-2)
        ).sum(1)
        # Normalized independent Student-t(3) background, scale 3 in project-preprocessed units.
        lq = (
            -2 * torch.log1p(y.square() / 27)
            + math.log(2 / (3 * math.pi * math.sqrt(3)))
        ).sum((1, 2))
        dim = y.shape[1] * 8
        base = -0.5 * (q - ld.sum(1) + dim * LOG2PI)
        return torch.cat(
            [
                base[..., None],
                lp[..., None],
                cross,
                gram.flatten(-2),
                lq[:, None, None].expand(-1, K, 1),
                torch.full_like(lp[..., None], dim),
            ],
            -1,
        )

    def forward(self, x):
        return likelihoods(self.features(x))


def likelihoods(f, w=None, fixed_prior=False):
    b, lp = f[..., 0], f[..., 1]
    if w is not None:
        a = w[:, :4]
        b = (
            b
            + (f[..., 2:6] * a).sum(-1)
            - 0.5
            * torch.einsum("ki,bkij,kj->bk", a, f[..., 6:22].unflatten(-1, (4, 4)), a)
        )
        lp = (lp + w[:, 4]).log_softmax(-1)
    if fixed_prior:
        lp = torch.full_like(lp, -math.log(K))
    return torch.logsumexp(lp + b, -1), f[:, 0, 22], f[:, 0, 23]


def score(f, w=None, fixed_prior=False):
    normal, background, dim = likelihoods(f, w, fixed_prior)
    return (background - normal) / dim


def cov_blocks(law):
    mu, ix, g, diag, v, ld, lp = law
    inv = 1 / diag
    u = inv * v
    cov = (
        torch.diag_embed(inv)
        - u.unsqueeze(-1) * u.unsqueeze(-2) / (1 + (v * u).sum(-1))[..., None, None]
    )
    return cov


def marginal_product(x, law):
    """Independent product of exact receiver marginals of the *same* normal mixture."""
    mu, ix, g, diag, v, ld, lp = law
    cov = cov_blocks(law)
    extra = torch.nn.functional.pad(sender(cov, ix)[..., :4, :4], (4, 0, 4, 0))
    cv = cov + g[..., None, None].square() * extra
    chol = torch.linalg.cholesky(cv)
    r = x[:, 64:].transpose(1, 2).unsqueeze(2) - mu
    quad = (
        torch.linalg.solve_triangular(chol, r.unsqueeze(-1), upper=False)
        .square()
        .sum((-1, -2))
    )
    local = -0.5 * (
        quad + 2 * chol.diagonal(dim1=-1, dim2=-2).log().sum(-1) + 8 * LOG2PI
    )
    return torch.logsumexp(local + lp[:, None], -1).sum(-1)


def dense(law):
    """Exact dense oracle for small mechanism panels only; physical receiver-major order."""
    mu, ix, g, diag, v, ld, lp = law
    b, c, k, _ = mu.shape
    cov = cov_blocks(law)
    eye = torch.eye(c * 8, device=mu.device, dtype=mu.dtype)
    inv_a = eye.expand(b, k, -1, -1).clone()
    bi = torch.arange(b, device=mu.device)[:, None, None, None]
    ki = torch.arange(k, device=mu.device)[None, :, None, None]
    ci = torch.arange(c, device=mu.device)[None, None, :, None]
    t = torch.arange(4, device=mu.device)
    inv_a[bi, ki, ci * 8 + 4 + t, ix[:, None, :, None] * 8 + t] += g.transpose(1, 2)[
        ..., None
    ]
    d = (
        cov.permute(0, 2, 1, 3, 4).unsqueeze(-2)
        * torch.eye(c, device=mu.device, dtype=mu.dtype)[None, None, :, None, :, None]
    ).reshape(b, k, c * 8, c * 8)
    return mu.transpose(1, 2).flatten(-2), inv_a @ d @ inv_a.mT, lp


def conditional(x, law, rc):
    means, cov, lp = dense(law)
    y = x[:, 64:].transpose(1, 2).flatten(1)
    grid = torch.arange(y.shape[-1], device=x.device).expand_as(y)
    selected = grid // 8 == rc[:, None]
    i, j = grid[selected].reshape(len(x), 8), grid[~selected].reshape(len(x), -1)
    b = torch.arange(len(x), device=x.device)[:, None, None, None]
    k = torch.arange(K, device=x.device)[None, :, None, None]
    sub = lambda first, second: cov[
        b, k, first[:, None, :, None], second[:, None, None, :]
    ]

    def subset(v, ids):
        return v.gather(-1, ids[:, None].expand(-1, K, -1))

    obs = y.gather(1, j)[:, None]
    peers = torch.distributions.MultivariateNormal(subset(means, j), sub(j, j))
    gain = torch.cholesky_solve(sub(j, i), peers.scale_tril).mT
    mean = subset(means, i) + (gain @ (obs - peers.loc).unsqueeze(-1)).squeeze(-1)
    cc = sub(i, i) - gain @ sub(j, i)
    weights = (lp + peers.log_prob(obs)).log_softmax(-1)
    return mean, cc, weights
