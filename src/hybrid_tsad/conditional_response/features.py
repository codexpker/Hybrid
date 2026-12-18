from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from ..conditional_local.own import LAGS
from ..conditional_local.detector import bands

EPS = 1e-6


class Reference(NamedTuple):
    sender: torch.Tensor
    lag: torch.Tensor
    ok: torch.Tensor
    levels: torch.Tensor
    u: torch.Tensor
    w: torch.Tensor
    z: torch.Tensor
    mask: torch.Tensor
    peer: torch.Tensor
    prediction: torch.Tensor


def read(raw, sender, lag, start, end):
    batch = torch.arange(len(raw), device=raw.device)[:, None, None]
    time = torch.arange(start, end, device=raw.device) - lag[..., None]
    return raw[batch, sender[..., None], time]


def reference(raw, v, stats, legal, alternate=None):
    count = stats[..., 0, 0] * 128
    rho = stats[..., 0, 1]
    strength = (count - 3).clamp_min(0).sqrt() * rho.abs().clamp_max(0.99999).atanh()
    index = strength.masked_fill(~legal, -torch.inf).argmax(-1)
    sender = index // len(LAGS)
    lag = torch.zeros_like(index)
    for k, d in enumerate(LAGS):
        lag = lag + d * (index % len(LAGS) == k)
    # Refit on the selected raw paired points, not on the standardized slope.
    x = read(raw, sender, lag, 32, 160)
    y = raw[..., 32:160]
    mask = read(v, sender, lag, 32, 160) & v[..., 32:160]
    m = mask.sum(-1)

    def mean(a):
        return (a * mask).sum(-1) / m.clamp_min(1)

    mx, my = mean(x), mean(y)
    dx = x - mx[..., None]
    dy = y - my[..., None]
    vx, vy = mean(dx.square()), mean(dy.square())
    ok = legal.any(-1) & (vx > 0) & (vy > 0) & (m >= 16)
    beta = mean(dx * dy) / torch.where(ok, vx, 1.0)
    bias = my - beta * mx
    scale = torch.maximum(
        mean((dy - beta[..., None] * dx).square()).sqrt(), 0.05 * vy.sqrt()
    ).clamp_min(EPS)
    corr = rho.gather(-1, index[..., None]).squeeze(-1)
    levels = torch.cat(
        [
            torch.stack([mx, my, beta * mx, bias, beta, scale], -1).asinh(),
            corr[..., None],
            (m / 128)[..., None],
        ],
        -1,
    )
    levels = levels.masked_fill(~ok[..., None], 0.0)
    # No selection on the current segment. Alternate is diagnostic only.
    peer = read(raw if alternate is None else alternate, sender, lag, 160, 192)
    current = read(v, sender, lag, 160, 192) & v[..., 160:] & ok[..., None]
    prediction = bias[..., None] + beta[..., None] * peer

    def norm(t):
        return (t / scale[..., None]).masked_fill(~current, 0.0)

    u = norm(raw[..., 160:] - my[..., None])
    w = norm(beta[..., None] * (peer - mx[..., None]))
    z = norm(raw[..., 160:] - prediction)
    return Reference(sender, lag, ok, levels, u, w, z, current, peer, prediction)


def spectral(u, w, complete):
    n = u.size(-1)
    U = torch.fft.rfft(u.contiguous(), norm="ortho")
    V = torch.fft.rfft(w.contiguous(), norm="ortho")
    membership = (bands(n, u)[1] > 0).float()
    power_u = U.abs().square()
    power_v = V.abs().square()
    total = (power_u + power_v) @ membership
    valid = complete[..., None] & (total > EPS)
    e = (U - V).abs().square() @ membership
    q = 2 * (U * V.conj()).imag @ membership
    r = (power_u - power_v) @ membership
    ratios = torch.stack([e, q, r], -1) / (total + EPS)[..., None]
    return torch.cat([ratios.masked_fill(~valid[..., None], 0), valid[..., None]], -1)


def features(ref, n, tf):
    z = ref.z[..., -n:]
    mask = ref.mask[..., -n:]
    k = mask.sum(-1)
    root = k.clamp_min(1).sqrt()
    signed = z.sum(-1) / root
    summary = torch.stack([signed, signed.abs(), z.norm(dim=-1) / root], -1).asinh()
    points = F.pad(z.asinh(), (32 - n, 0))
    valid = F.pad(mask.float(), (32 - n, 0))
    freq = (
        spectral(ref.u[..., -n:], ref.w[..., -n:], k == n).flatten(-2)
        if tf
        else z.new_zeros(*k.shape, 16)
    )
    return torch.cat([ref.levels, (k / n)[..., None], points, valid, summary, freq], -1)


class Response(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ("T", "TF"):
            raise ValueError(mode)
        self.mode = mode
        self.weight = nn.Parameter(torch.zeros(64, 92))

    def forward(self, ref, n):
        return F.linear(features(ref, n, self.mode == "TF"), self.weight)
