"""Target mean permissions for the protected, triangular trajectory law."""

from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from .joint_trajectory import sender, shift4
from .normal_evidence import score as calibration_score, source
from .protected_eval import parent
from .train import batches, normal_groups

OUT = Path("results/protected_target_response")
LEVEL = 5
PARAMS = 3 + LEVEL + 2
TERMS = 2 * LEVEL + 2


def structure(model, x):
    b, center, _, edge, g, p, ld, desc, state, role = model.structure(
        x, return_state=True
    )
    logs, prior = model.noise(
        desc
    )  # source functions evaluated before target increments
    role = role.tanh()
    z = torch.cat((torch.ones_like(g[..., None]), role + (1 + role) * state.tanh()), -1)
    delta = center - b
    y = x[:, 64:].mT
    transmission = g[..., None] * shift4(sender(y - b, edge))
    old_residual = y - center - transmission
    incoming = (
        g[..., None, None]
        * sender(z, edge)[..., None]
        * shift4(torch.ones_like(y)).unsqueeze(-2)
    )
    design = torch.cat(
        (
            z[..., None].expand(-1, -1, -1, 8) - incoming,
            delta.unsqueeze(-2),
            transmission.unsqueeze(-2),
            -incoming,
        ),
        -2,
    )
    return b, center, edge, g, z, p, ld, logs, prior, old_residual, design


def prediction(parts, y, w):
    b, center, edge, g, z = parts[:5]
    offset = (z * w[3 : 3 + LEVEL]).sum(-1, keepdim=True)
    adapted_b = b + offset
    adapted_center = center + offset + (center - b) * w[-2].tanh()
    adapted_g = g * (1 + w[-1].tanh())
    return adapted_b, adapted_center + adapted_g[..., None] * shift4(
        sender(y - adapted_b, edge)
    )


def coefficients(w):
    h = w[3 : 3 + LEVEL]
    rd, rg = w[-2:].tanh().unbind()
    return torch.cat((h, rd[None], rg[None], h * rg))


def pack(parts):
    p, ld, logs, prior, e, D = parts[5:]
    tau = logs.exp()
    q = (e.unsqueeze(-2) @ p @ e.unsqueeze(-1))[..., 0, 0]
    dim = e.shape[1] * 8
    base = torch.stack(
        (
            (q[..., None] * tau).sum(1),
            (ld[..., None] + 8 * logs).sum(1),
            prior,
            torch.full_like(prior, dim),
        ),
        -1,
    )
    DP = D @ p
    cross = (DP @ e.unsqueeze(-1)).squeeze(-1)
    gram = DP @ D.mT
    return torch.cat(
        (
            base,
            torch.einsum("bck,bcj->bkj", tau, cross),
            torch.einsum("bck,bcij->bkij", tau, gram).flatten(-2),
        ),
        -1,
    )


@torch.no_grad()
def features(model, x):
    return pack(structure(model, x))


def score(f, w):
    coef = coefficients(w)
    cross = f[..., 4 : 4 + TERMS]
    gram = f[..., 4 + TERMS :].unflatten(-1, (TERMS, TERMS))
    q = f[..., 0] - 2 * (cross * coef).sum(-1) + ((gram @ coef) * coef).sum(-1)
    return calibration_score(torch.cat((q[..., None], f[..., 1:4]), -1), w[:3])


def penalty(w):
    return 0.01 * (
        w[:3].square().mean()
        + w[3 : 3 + LEVEL].square().mean()
        + w[-2:].square().mean()
    )


@lru_cache(6)
@torch.no_grad()
def replay(seed, init):
    original, b, s = source(seed, init)
    rng = np.random.default_rng(88013)
    m, _ = parent("protected", seed, init)
    bank = [[], []]
    data = normal_groups("source")["fit"]
    for _ in range(8):
        for j, x in enumerate(batches(data, rng, 32)):
            bank[j].append(features(m, x))
    bank = [torch.cat(v) for v in bank]
    for a, v in zip(original, bank, strict=True):
        torch.testing.assert_close(a, v[..., :4], rtol=0, atol=0)
    return bank, b, s
