"""Suffix statistics on the unchanged causal reference. No fitted parameters."""

import math
from types import SimpleNamespace
import torch
from ..conditional_response.features import read, reference
from ..tf_multiscale.model import raw_inputs, statistics
from ..tf_pool.scores import weak
from ..tf_local_v13.panel import shared, old, fixed

VAR = [
    "Old",
    "Tail",
    "D00",
    "D01",
    "D10",
    "D11",
    "Old1",
    "D01_end",
    "D10_end",
    "D11_end",
]
PARENTS = ["Z0", "F"]
FULL = [a + "." + b for a in PARENTS for b in VAR + ["off"]]
PROBES = ["g32", "g64"]
NAMES = VAR + PROBES + FULL
DIAG = "sender lag ok rho sy sigma raw_sd floored lag1 phi sv pairs history_peak current_rms fallback support".split()


def fit(b, alternate=None):
    x, v, _, raw, _ = raw_inputs(b, b.isfinite())
    if b.dtype == torch.float64:
        # Diagnostic only. Original statistics() forces pair masks to FP32.
        from ..conditional_local.detector import shifted

        y = x[..., 32:160]
        z = shifted(x, 160, 128).flatten(1, 2)
        a = v[..., 32:160].double()
        peer = shifted(v, 160, 128).flatten(1, 2).double()
        count = a @ peer.mT
        n = count.clamp_min(1)
        sy = y @ peer.mT
        sz = a @ z.mT
        yy = (y.square() @ peer.mT - sy.square() / n).clamp_min(0)
        zz = (a @ z.square().mT - sz.square() / n).clamp_min(0)
        rho = ((y @ z.mT - sy * sz / n) / (yy * zz).clamp_min(1e-10).sqrt()).clamp(
            -1, 1
        )
        stats = torch.stack([count / 128, rho], -1).unsqueeze(-2)
        ok = (count >= 16) & (yy > 1e-5) & (zz > 1e-5)
    else:
        stats, ok, _ = statistics(x, v, False)
    legal = ok & ~torch.eye(
        x.size(1), device=x.device, dtype=torch.bool
    ).repeat_interleave(7, 1)
    return reference(raw, v, stats, legal, alternate), raw, v


def history(ref, raw, v):
    x = read(raw, ref.sender, ref.lag, 32, 160)
    y = raw[..., 32:160]
    mask = read(v, ref.sender, ref.lag, 32, 160) & v[..., 32:160] & ref.ok[..., None]

    def mean(z):
        return (z * mask).sum(-1) / mask.sum(-1).clamp_min(1)

    mx, my = mean(x), mean(y)
    dx, dy = x - mx[..., None], y - my[..., None]
    beta = mean(dx * dy) / torch.where(ref.ok, mean(dx.square()), 1.0)
    sy = mean(dy.square()).sqrt()
    e = (y - ((my - beta * mx)[..., None] + x * beta[..., None])).masked_fill(~mask, 0)
    sd = mean((dy - beta[..., None] * dx).square()).sqrt()
    scale = torch.maximum(sd, sy * 0.05).clamp_min(1e-6)
    adjacent = mask[..., 1:] & mask[..., :-1]
    a = e[..., :-1] * adjacent
    b = e[..., 1:] * adjacent
    n = adjacent.sum(-1)
    den = a.square().sum(-1)
    phi = ((a * b).sum(-1) / den.clamp_min(1e-12)).clamp(-0.95, 0.95)
    sv = torch.maximum(
        ((b - phi[..., None] * a).square().sum(-1) / n.clamp_min(1)).sqrt(), 0.05 * sy
    ).clamp_min(1e-6)
    good = (n >= 16) & (den >= 1e-12) & ref.ok

    def center(q):
        return q - adjacent * (q.sum(-1) / n.clamp_min(1))[..., None]

    l, r = center(a), center(b)
    lag1 = (l * r).sum(-1) / (l.norm(dim=-1) * r.norm(dim=-1)).clamp_min(1e-12)
    return e, mask, scale, sd, sy, lag1, phi, sv, n, good


def suffix(z, mask, err, prev, phi, sv, ok, last_valid):
    n = torch.arange(1, 33, device=z.device, dtype=z.dtype)
    k = mask.flip(-1).to(z.dtype).cumsum(-1)
    t = z.masked_fill(~mask, 0).flip(-1).cumsum(-1) / k.clamp_min(1).sqrt()
    lag = torch.cat([prev[..., None], err[..., :-1]], -1)
    innov = ((err - phi[..., None] * lag) / sv[..., None]).flip(-1)
    a = (1 - phi)[..., None]
    ar = (innov + a * (innov.cumsum(-1) - innov)) / (1 + (n - 1) * a.square()).sqrt()
    full = (
        (k == n)
        & torch.cat([last_valid[..., None], mask[..., :-1]], -1).flip(-1)
        & ok[..., None]
    )
    return t, torch.where(full, ar, t), k / n, full


def logs(t, w):
    u = torch.logaddexp(t, -t) - math.log(2) - 0.5
    ok = (w > 0).any(-1, True)
    lw = torch.where(ok, w, 1.0).log()
    return (lw + u).masked_fill(~ok, -torch.inf), lw.masked_fill(~ok, -torch.inf)


def reduce(x, y):
    ok = y.isfinite().any(-1)
    g = (x.logsumexp(-1) - y.logsumexp(-1)).masked_fill(~ok, 0)
    return (g * 0.5).tanh(), g


def limit(t):
    return 4 * (t / torch.hypot(torch.full_like(t, 4), t))


def measure(b, alternate=None, detail=False):
    ref, raw, v = fit(b, alternate)
    m = ref.mask & ref.ok[..., None]
    z = ref.z
    e, hm, s, sd, sy, lag1, phi, sv, n, ok = history(ref, raw, v)
    err = (raw[..., 160:] - ref.prediction).masked_fill(~m, 0)
    t, h, frac, full = suffix(z, m, err, e[..., -1], phi, sv, ok, hm[..., -1])
    rho = ref.levels[..., 6]
    ns = (4, 8, 16, 32)
    tk = torch.stack([m[..., -i:].sum(-1) for i in ns], -1).to(z.dtype)
    sparse = torch.stack([z[..., -i:].sum(-1) for i in ns], -1) / tk.clamp_min(1).sqrt()
    sw = rho.square()[..., None] * torch.stack(
        [tk[..., j] / i for j, i in enumerate(ns)], -1
    )
    prior = torch.arange(1, 33, device=b.device)
    dense = (
        rho.square()[..., None]
        * frac
        * torch.where(prior <= 8, 1 / 16, torch.where(prior <= 16, 1 / 32, 1 / 64))
    )
    end = rho.square()[..., None] * frac[..., :1]
    old4, old1 = weak(ref, True)
    totals = []
    local = []
    parts = []
    peaks = []
    clipped, arclip = limit(t), limit(h)
    for j, (u, w) in enumerate(
        [
            (sparse, sw),
            (limit(sparse), sw),
            (t, dense),
            (clipped, dense),
            (h, dense),
            (arclip, dense),
            (t[..., :1], end),
            (clipped[..., :1], end),
            (h[..., :1], end),
            (arclip[..., :1], end),
        ]
    ):
        x, y = logs(u, w)
        value, g = reduce(x.flatten(1), y.flatten(1))
        if j == 0:
            before = g
            q, r = logs(u.double(), w.double())
            precise = reduce(q.flatten(1), r.flatten(1))[1]
        direct = {0: old4, 6: old1}.get(j)
        totals.append(direct[0] if direct else value)
        if detail:
            local.append(direct[1] if direct else reduce(x, y)[0])
            parts.append(torch.stack([x.logsumexp(-1), y.logsumexp(-1)], -1))
            peaks.append(
                (x.flatten(1).amax(1) - x.flatten(1).logsumexp(1)).exp().nan_to_num()
            )
    values = torch.stack(totals + [before, precise], 1)
    if not detail:
        return values
    diag = torch.stack(
        [
            ref.sender,
            ref.lag,
            ref.ok,
            rho,
            sy,
            s,
            sd,
            sd < s,
            lag1,
            phi,
            sv,
            n,
            e.abs().amax(-1) / s,
            (err.square().sum(-1) / m.sum(-1).clamp_min(1)).sqrt(),
            ((~full) & (dense > 0)).sum(-1),
            (dense > 0).sum(-1),
        ],
        -1,
    )
    return (
        values,
        torch.stack(local, -1),
        torch.stack(parts, 2),
        torch.stack(peaks, 1),
        diag,
        e / s[..., None],
        z,
    )


def attach(base, gamma, values):
    w = values[:, : len(VAR)].float()
    return torch.cat(
        [torch.cat((q[:, None] + g * w, q[:, None]), 1) for q, g in zip(base.T, gamma)],
        1,
    )


class Parents:
    def __init__(self, k):
        self.c = old.parent(k)
        self.z = old.parent(k, "Z0")
        self.scale = old.frozen(k)
        self.gamma = (self.z.gamma, self.c.gamma)
        # Reuse shared() with the original Z0 reader and Pool to expose B2 exactly.
        self.base = SimpleNamespace(reader=self.z.reader, w=self.z.w, gamma=0.0)

    def forward(self, x, alt=None):
        a, _, v, _, base, _, _ = shared(self.c, self.base, x, alt)
        a = a.clone()
        a[:, 4] = 0
        a[:, 0] = a[:, 7]
        return torch.stack([base, fixed(a, v, self.scale)], 1)

    def legacy(self, x, alt=None):
        a, _, v, _, z, _, _ = shared(self.c, self.z, x, alt)
        return torch.stack([z, fixed(a, v, self.scale)], 1)

    def __call__(self, x):
        values = measure(x)
        return attach(self.forward(x), self.gamma, values)
