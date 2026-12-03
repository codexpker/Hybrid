"""Learn a protected receiver level inside the existing triangular normal trajectory density."""

import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .joint_trajectory import sender, shift4
from .normal_evidence import score as calibration_score
from .target_response import penalty

OUT = Path("results/protected_peer_state")
ARMS = ("peer", "summary", "uniform")
WIDTH = 12
SHAPES = (
    (12, 13),
    (12,),
    (12, 9),
    (12,),
    (12, 12),
    (12,),
    (12, 24),
    (12,),
    (1, 12),
    (1,),
)
SIZES = [math.prod(s) for s in SHAPES]
COUNT = sum(SIZES)
# receiver query, peer token, state, protected ten-parameter features, edge, tau,
# determinant, prior, baseline energy, innovation crosses and Gram for four directions.
SPLITS = (13, 9, 4, 5, 1, 2, 2, 2, 1, 4, 16)


def initial(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = [nn.Linear(i, o) for o, i in SHAPES[::2]]
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
        return torch.cat(
            [p.detach().flatten() for layer in layers for p in layer.parameters()]
        ).cuda()


def level(query, peer, state, flat, arm):
    params = [p.reshape(s) for p, s in zip(flat.split(SIZES), SHAPES)]

    def linear(x, i):
        return F.linear(x, params[2 * i], params[2 * i + 1])

    q = linear(query, 0).tanh()
    if arm == "summary":
        basis = torch.eye(4, device=q.device).expand(*state.shape[:2], 4, 4)
        tokens = torch.cat((basis, basis * state[..., None], state[..., None]), -1)
        v = linear(F.silu(linear(tokens, 1)), 2)
        a = (v * q.unsqueeze(-2)).sum(-1).div(math.sqrt(WIDTH)).softmax(-1)
        read = (a[..., None] * v).sum(-2)
    else:
        v = linear(F.silu(linear(peer, 1)), 2)
        c = v.shape[1]
        if c == 1:
            read = torch.zeros_like(v)
        elif arm == "uniform":
            read = (v.sum(1, True) - v) / (c - 1)
        else:
            mask = torch.eye(c, dtype=torch.bool, device=q.device)
            logits = (q @ v.mT) / math.sqrt(WIDTH)
            read = logits.masked_fill(mask, -torch.inf).softmax(-1) @ v
    return linear(F.silu(linear(torch.cat((q, read), -1), 3)), 4).squeeze(-1)


@torch.no_grad()
def features(parent, x, details=False):
    b, center, _, ix, g, p, ld, desc, state, role = parent.structure(
        x, return_state=True
    )
    h = x[:, :64].mT
    mean = h.mean(-1, True)
    sd = (0.01 + h.var(-1, correction=0)).log()[..., None] / 2
    patch = h.unflatten(-1, (8, 8)).mean(-1)
    centered = (h - mean).unflatten(-1, (8, 8)).mean(-1)
    query = torch.cat((centered.asinh(), sd, role.tanh()), -1)
    token = torch.cat((patch.asinh(), sd), -1)
    z = torch.cat(
        (torch.ones_like(g[..., None]), role.tanh() + (1 + role.tanh()) * state.tanh()),
        -1,
    )
    delta = center - b
    y = x[:, 64:].mT
    trans = g[..., None] * shift4(sender(y - b, ix))
    e = y - center - trans
    one = torch.ones_like(e)
    D = torch.stack((one, g[..., None] * shift4(one), delta, trans), -2)
    dp = D @ p
    q = (e.unsqueeze(-2) @ p @ e.unsqueeze(-1))[..., 0, 0, None]
    tau, lp = parent.noise(desc)
    f = torch.cat(
        (
            query,
            token,
            state,
            z,
            ix[..., None],
            tau.exp(),
            ld[..., None] + 8 * tau,
            lp[:, None].expand_as(tau),
            q,
            (dp @ e[..., None]).squeeze(-1),
            (dp @ D.mT).flatten(-2),
        ),
        -1,
    )
    return (f, (b, center, ix, g, p, e, D, y)) if details else f


def distribution(f, flat, w, arm):
    query, token, state, z, ix, tau, ld, lp, q, cross, gram = f.split(SPLITS, -1)
    offset = level(query, token, state, flat, arm) + (z * w[3:8]).sum(-1)
    rd, rg = w[8:10].tanh().unbind()
    ix = ix[..., 0].long()
    co = torch.stack(
        (
            offset,
            -(1 + rg) * offset.gather(1, ix),
            rd.expand_as(offset),
            rg.expand_as(offset),
        ),
        -1,
    )
    energy = (
        q[..., 0]
        - 2 * (cross * co).sum(-1)
        + ((gram.unflatten(-1, (4, 4)) @ co[..., None])[..., 0] * co).sum(-1)
    )
    return torch.stack(
        (
            (energy[..., None] * tau).sum(1),
            ld.sum(1),
            lp[:, 0],
            torch.full_like(lp[:, 0], 8 * f.size(1)),
        ),
        -1,
    ), co


def score(f, flat, w, arm):
    return calibration_score(distribution(f, flat, w, arm)[0], w[:3])


def norm(w):
    return penalty(w[:10]) + 0.01 * w[10:].square().mean()


def predictors(f, raw, flat, w, arm):
    stats, co = distribution(f, flat, w, arm)
    b, center, ix, g, p, e, D, y = raw
    change = (D * co[..., None]).sum(-2)
    return y - e + change, e - change, co[..., 0], calibration_score(stats, w[:3])
