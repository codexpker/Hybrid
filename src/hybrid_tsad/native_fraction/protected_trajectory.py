"""A source-protected structural mean and normalized local-innovation alternative."""

import math
import torch
from torch import nn
from .joint_trajectory import K, LOG2PI, shift4, sender
from .trajectory_gap import self_mean
from .operating_state import parent as old_parent


def lag_four(h):
    """Same sender and validated slope as the frozen CoherentState lag-four edge."""
    y = h[..., 16:48]
    u = h[..., 12:44]
    yc = y - y.mean(-1, True)
    uc = u - u.mean(-1, True)
    sy = (yc.square().mean(-1, True) + 1e-6).sqrt()
    su = (uc.square().mean(-1, True) + 1e-6).sqrt()
    corr = (yc @ uc.mT / 32) / (sy * su.mT)
    strength = corr.abs().masked_fill(
        torch.eye(h.shape[1], device=h.device, dtype=torch.bool), -2
    )
    ix = strength.argmax(-1)
    sd = sender(su, ix)
    beta = corr.gather(-1, ix[..., None]) * sy / sd
    valid = (
        strength.topk(2).values.diff().abs() > 1e-6
        if h.shape[1] > 1
        else torch.zeros_like(ix[..., None], dtype=torch.bool)
    )
    past = sender(h[..., 44:60], ix)
    dest = h[..., 48:64]
    s2 = h.var(-1, correction=0, keepdim=True) + 0.01
    risk = (
        (dest - dest.mean(-1, True)) - beta * (past - past.mean(-1, True))
    ).square().mean(-1, True) / s2
    var = (dest - dest.mean(-1, True)).square().mean(-1, True) / s2
    leverage = (
        1 + ((past - sender(u.mean(-1, True), ix)) / sd).square().mean(-1, True)
    ) / 32
    return ix, ((valid & (risk < var)) * beta / (1 + risk * (1 + leverage))).squeeze(-1)


class Noise(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Linear(4, K)
        self.prior = nn.Linear(4, K)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.prior.weight)
        with torch.no_grad():
            self.scale.bias.copy_(torch.tensor([-0.2, 0.2]))
            self.prior.bias.zero_()

    def forward(self, desc):
        return 4 * (self.scale(desc) / 4).tanh(), self.prior(desc.mean(1)).log_softmax(
            -1
        )


class Protected:
    def __init__(self, seed, init, arm):
        self.old, self.parent_sha = old_parent("envelope_full", seed, init)
        self.noise = Noise().cuda()
        self.arm = arm

    def structure(self, x, *, return_state=False):
        h = x[:, :64].mT
        b, state, role_loading = self_mean(self.old, h, return_state=True)
        xb = torch.cat([h, b], -1).mT
        proposal, cert, p, logv, _, _, coef, *_ = self.old.parts(xb)
        delta = proposal - cert
        ix, k = lag_four(h)
        g = k * coef[..., 2]
        p = p * (-logv).exp()[..., None, None]
        logdet = torch.linalg.slogdet(p).logabsdet
        anchor = (
            b if self.arm == "protected" else b - b.mean(-1, True) + h.mean(-1, True)
        )
        center = anchor + delta
        # Centering the transmitted innovation at b is identical in the two matched arms.
        loc = center + g[..., None] * shift4(sender(center - b, ix))
        desc = torch.stack(
            [
                logdet / 8,
                (0.01 + h.var(-1, correction=0)).log() / 2,
                torch.linalg.vector_norm(delta, dim=-1).div(math.sqrt(8)).log1p(),
                g.asinh(),
            ],
            -1,
        )
        parts = (b, center, loc, ix, g, p, logdet, desc)
        return (*parts, state, role_loading) if return_state else parts

    def raw(self, x):
        b, center, _, ix, g, p, ld, desc = self.structure(x)
        y = x[:, 64:].mT
        tx = g[..., None] * shift4(sender(y - b, ix))
        e = y - center - tx
        design = torch.stack(
            [
                torch.ones_like(e),
                center.mean(-1, True).expand_as(e),
                center - center.mean(-1, True),
                tx,
            ],
            -2,
        )
        pe = (p @ e[..., None]).squeeze(-1)
        q = (e * pe).sum(-1)
        cross = (design @ pe[..., None]).squeeze(-1)
        gram = design @ p @ design.mT
        return desc, q, ld, cross, gram

    def features(self, x):
        desc, q, ld, cross, gram = self.raw(x)
        logs, lp = self.noise(desc)
        tau = logs.exp()
        qc = q[..., None] * tau
        d = 8 * x.shape[-1]
        base = -0.5 * (qc.sum(1) - (ld[..., None] + 8 * logs).sum(1) + d * LOG2PI)
        mixq = (
            lp
            + base
            + torch.logsumexp(qc / 4 - 4 * math.log(2), dim=1)
            - math.log(x.shape[-1])
        ).logsumexp(-1)
        cross = torch.einsum("bck,bci->bki", tau, cross)
        gram = torch.einsum("bck,bcij->bkij", tau, gram)
        return torch.cat(
            [
                base[..., None],
                lp[..., None],
                cross,
                gram.flatten(-2),
                mixq[:, None, None].expand(-1, K, 1),
                torch.full_like(lp[..., None], d),
            ],
            -1,
        )

    def dense(self, x):
        b, _, loc, ix, g, p, _, desc = self.structure(x)
        logs, lp = self.noise(desc)
        cov = (
            torch.linalg.inv(p.double()).to(p.dtype).unsqueeze(2)
            * (-logs).exp()[..., None, None]
        )
        n, c, _, _, _ = cov.shape
        a = torch.eye(8 * c, device=x.device).expand(n, -1, -1).clone()
        batch = torch.arange(n, device=x.device)[:, None, None]
        receiver = torch.arange(c, device=x.device)[None, :, None]
        t = torch.arange(4, device=x.device)
        a[batch, receiver * 8 + 4 + t, ix[..., None] * 8 + t] += g[..., None]
        return loc.flatten(1), cov, a, lp


def source_nll(noise, desc, q, ld):
    logs, lp = noise(desc)
    base = -0.5 * (
        q[..., None] * logs.exp() - ld[..., None] - 8 * logs + 8 * LOG2PI
    ).sum(1)
    return -(lp + base).logsumexp(-1) / (8 * desc.shape[1])
