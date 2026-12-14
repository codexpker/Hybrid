"""Receiver-specific evidence from the visible prefix only."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import LAGS, LagRead, MaskedDetector, N, P, group_mean_values


def statistics(y, valid, index, end=160, minimum=16):
    # y already zero where invalid. Matrix axes: receiver x (sender, lag).
    b, c, t = y.shape
    a = y[:, :, :end]
    u = valid[:, :, :end].float()
    sel = index[:, :end]
    x = y[:, :, sel.clamp_min(0)].flatten(1, 2)
    w = (valid[:, :, sel.clamp_min(0)] & (sel >= 0)).flatten(1, 2).float()
    x = x * w
    n = u @ w.mT
    sy = a @ w.mT
    sx = u @ x.mT
    den = n.clamp_min(1)
    yy = a.square() @ w.mT - sy.square() / den
    xx = u @ x.square().mT - sx.square() / den
    xy = a @ x.mT - sy * sx / den
    ix = torch.arange(c, device=y.device)
    ok = (
        (n >= minimum)
        & (xx > 1e-6)
        & (yy > 1e-6)
        & (ix[:, None] != ix.repeat_interleave(len(LAGS))[None, :])
    )
    rho = (xy / (xx.clamp_min(1e-6) * yy.clamp_min(1e-6)).sqrt()).clamp(
        -0.99999, 0.99999
    ) * ok
    slope = (xy / xx.clamp_min(1e-6)) * ok
    strength = rho.abs().atanh() * (n - 3).clamp_min(0).sqrt()
    return strength, rho, n, slope, (sy - slope * sx) / den, ok


def best(stats):
    score, j = stats[0].max(-1)
    return (score, j, *[p.gather(-1, j[..., None]).squeeze(-1) for p in stats[1:5]])


def driver(y, valid, index, j, start=0):
    b, c, t = y.shape
    time = index[j % len(LAGS), start:]
    idx = (j // len(LAGS))[..., None] * t + time.clamp_min(0)

    def take(x):
        return x.flatten(1).gather(1, idx.flatten(1)).view_as(idx)

    return take(y), take(valid) & (time >= 0)


class GuidedRead(LagRead):
    def guide_bias(self, y, valid):
        st = statistics(y, valid, self.offset)
        strength, rho, n, slope, _, ok = st
        g = self.guide
        bias = g[0] * (strength - 4).clamp(0, 12) + ok * (
            g[1] * rho + g[2] * n / 80 + g[3] * slope.tanh() + g[4] * rho.square()
        )
        if hasattr(self, "mix"):
            score, j, _, _, beta, intercept = best(st)
            x, vis = driver(y, valid, self.offset, j)
            use = (
                vis.unflatten(-1, (N, P))
                & self.inside.T[j % len(LAGS)][..., None]
                & (score >= 4)[..., None, None]
            )
            # Do not extrapolate a near-constant covariate. All quantities
            # come from the common visible prefix of the selected pair.
            joint = (vis & valid)[..., :160]
            count = joint.sum(-1, keepdim=True).clamp_min(1)
            avg = (x[..., :160] * joint).sum(-1, keepdim=True) / count
            var = ((x[..., :160] - avg).square() * joint).sum(-1, keepdim=True) / count
            stable = (var >= 1e-6) & ((x - avg).square() <= 16 * var)
            use = use & stable.unflatten(-1, (N, P))
            self.direct = (
                use,
                (x * beta[..., None] + intercept[..., None]).unflatten(-1, (N, P)),
            )
        return bias

    def forward(
        self,
        hidden,
        visible,
        valid,
        alpha_override=None,
        break_kv=False,
        details=False,
        permute_legal_value=False,
    ):
        # hidden B,C,N,D; raw visible and valid B,C,W. No original patch argument.
        b, c, _, _ = hidden.shape
        # Self control removes peer information from the order context as well as K/V.
        if self.arm == "global_order":
            alpha = self.theta.sigmoid().expand(b, N)
        else:
            alpha = (
                self.order(hidden if self.arm == "self" else hidden.mean(1))
                .squeeze(-1)
                .sigmoid()
            )
        if self.arm in ("alpha0", "alpha1", "sync_time"):
            alpha = torch.full_like(alpha, float(self.arm == "alpha1"))
        if alpha_override is not None:
            alpha = torch.full_like(alpha, float(alpha_override))
        seg = visible[
            :, :, self.index
        ]  # B,C,N,L,P -- original-time slicing BEFORE rotation
        visibility = valid[:, :, self.index] & self.inside[None, None, :, :, None]
        seg = seg * visibility
        realphase = -math.pi / 2 * alpha[..., None] * self.modes
        if self.arm == "self":
            re = torch.einsum(
                "if,bcnf,jf->bcnij", self.basis, realphase.cos(), self.basis
            )
            im = torch.einsum(
                "if,bcnf,jf->bcnij", self.basis, realphase.sin(), self.basis
            )
            zr = torch.einsum("bcnlt,bcnft->bcnlf", seg, re)
            zi = torch.einsum("bcnlt,bcnft->bcnlf", seg, im)
        else:
            re = torch.einsum(
                "if,bnf,jf->bnij", self.basis, realphase.cos(), self.basis
            )
            im = torch.einsum(
                "if,bnf,jf->bnij", self.basis, realphase.sin(), self.basis
            )
            zr = torch.einsum("bcnlt,bnft->bcnlf", seg, re)
            zi = torch.einsum("bcnlt,bnft->bcnlf", seg, im)
        coef = torch.cat((zr.unflatten(-1, (4, 4)), zi.unflatten(-1, (4, 4))), -1)
        # B,N,band,C,L,8. Encoding is from this SAME masked view.
        coef = coef.permute(0, 2, 4, 1, 3, 5)
        h = hidden.permute(0, 2, 1, 3)[:, :, None, :, None, :].expand(
            -1, -1, 4, -1, len(LAGS), -1
        )
        vis = visibility.permute(0, 2, 1, 3, 4)[:, :, None].expand(
            -1, -1, 4, -1, -1, -1
        )
        lag = (
            (self.index[-1, 0, 0] - self.index[-1, :, 0])
            .float()
            .div(32)[None, None, None, None, :, None]
            .expand(b, N, 4, c, -1, -1)
        )
        token = torch.cat((coef, vis.to(visible.dtype), lag, h), -1).flatten(3, 4)
        key = self.key(token) + self.band[None, None, :, None, :]
        val = self.value(token)
        if self.arm == "group_mean":
            val = group_mean_values(val, visibility)
        # The intervention disrupts key/value association only, never joint variable relabeling.
        if break_kv:
            val = val.roll(1, dims=-2)
        q = (
            self.query(hidden).permute(0, 2, 1, 3)[:, :, None]
            + self.band[None, None, :, None, :]
        )
        legal = visibility.any(-1).permute(0, 2, 1, 3).flatten(-2)
        permutation_counts = None
        if permute_legal_value:
            if self.arm != "full" or break_kv:
                raise ValueError(
                    "Fixed legal permutation is a separate full-read intervention"
                )
            from .attribution import legal_permutation

            val, permutation_counts = legal_permutation(
                {"value": val, "visibility": visibility, "legal": legal}
            )
        if self.arm in ("lag0", "sync_time"):
            legal = legal & (
                torch.arange(c * len(LAGS), device=legal.device) % len(LAGS) == 0
            )
        allow = legal[:, :, None, None, :].expand(-1, -1, 4, c, -1)
        if self.arm == "self":
            own = torch.arange(c, device=legal.device)
            allow = (
                allow
                & (own[:, None] == own.repeat_interleave(len(LAGS))[None, :])[
                    None, None, None
                ]
            )
        if getattr(self, "peers_only", False):
            ids = torch.arange(c, device=legal.device)
            allow = allow & (ids[:, None] != ids.repeat_interleave(len(LAGS))[None, :])
        bias = (
            self.guide_bias(visible, valid)[:, None, None]
            if hasattr(self, "guide")
            else None
        )
        # Explicit zero fallback: SDPA returns zero with all-false boolean rows.
        read = F.scaled_dot_product_attention(
            q,
            key,
            val,
            attn_mask=allow
            if bias is None
            else bias.masked_fill(~allow[:, :, :1], -torch.inf),
            dropout_p=0.0,
        )
        weights = self.band_weight(hidden).softmax(-1).permute(0, 2, 3, 1)
        read = (read * weights[..., None]).permute(0, 3, 1, 2, 4).flatten(-2)
        delta = self.output(read)
        if details:
            logits = q @ key.mT / 4 + (0 if bias is None else bias)
            attn = logits.masked_fill(~allow, -1e9).softmax(-1) * allow
            return delta, dict(
                alpha=alpha,
                attention=attn,
                legal=allow,
                delta=delta,
                permutation_counts=permutation_counts,
            )
        return delta


class Guided(MaskedDetector):
    def __init__(self, variant):
        assert variant in ("B1", "B2", "B1time", "B2time")
        super().__init__(
            "alpha0" if variant.endswith("time") else "full", restore_range=True
        )
        self.model_type = "guided_" + variant
        self.read.__class__ = GuidedRead
        self.read.register_buffer(
            "offset", torch.arange(192)[None] - torch.tensor(LAGS)[:, None]
        )
        self.read.guide = nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]))
        if variant.startswith("B2"):
            self.read.mix = nn.Parameter(torch.tensor(0.5))

    def view(self, *args, **kwargs):
        pred, info = super().view(*args, **kwargs)
        if hasattr(self.read, "mix"):
            use, ref = self.read.direct
            del self.read.direct
            pred = torch.where(
                use, pred + self.read.mix.clamp(0, 1) * (ref - pred), pred
            )
        return pred, info
