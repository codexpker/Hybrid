"""Frozen C evidence. The detector has no access to domain, episode or treatment metadata."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..tf_five.model import Detector, local_inputs, new_head
from ..tf_five.adapt import state_id
from ..tf_pool.scores import weak, combine, add
from ..tf_calibration import core
from .plan import ROOT, read, digest, STATES, D


def parent(seed, name="C"):
    n = Detector(seed, name, "Z")
    assert state_id(n) == read(ROOT / "lock.json")["assets"][str(seed)][name]
    return n


def pool(f, v):
    mask = v[..., None]
    den = mask.sum(1).clamp_min(1).float()
    x = f[..., :28]
    mean = x.masked_fill(~mask, 0).sum(1) / den
    safe = x.masked_fill(~mask, -torch.inf).masked_fill(~mask.any(1, True), 0)
    lme = (safe.logsumexp(1) - den.log()).masked_fill(~mask.any(1), 0)
    return torch.cat([mean, lme], -1).flatten(1)


def extract(net, x, mask=None, alt=None):
    v = x.isfinite()
    if mask is not None:
        v = v & mask
    z, _, ref, _ = net.m(x, v, detail=True, alternate=alt)
    X, _, (p, eo, ej, O, J) = combine(z[0], net.w, net.m.tf.bias, True)
    W, W1 = weak(ref)
    h = add(X, net.gamma, W)
    f, valid = local_inputs(z[0], ref, v)
    return (
        torch.stack((h, p, O, J, net.gamma * W, eo, ej, X, W, W1), 1),
        f,
        valid,
        pool(f, valid),
    )


def statistics(samples):
    a, c = [np.concatenate(t).astype(np.float64) for t in zip(*samples)]
    assert a.shape == (1920, 10) and c.shape == (1920, 224)
    X = a[:, 7]
    R = a[:, 2] + a[:, 3]

    def quant(x, q):
        return np.quantile(x, q, axis=0, method="linear")

    def iqr(x):
        return np.diff(quant(x, [0.25, 0.75]))[0]

    b = np.diff(quant(a[:, 0], [0.1, 0.9]))[0] * 0.5
    scales = [b, iqr(X), iqr(R)]
    assert np.isfinite(scales).all() and min(scales) > 0
    src = a[:, [0, 2, 3]]
    v8 = core.fit(src, src)
    return dict(
        m=quant(a[:, 1:5], 0.5).tolist(),
        b=float(b),
        iqrX=float(iqr(X)),
        iqrR=float(iqr(R)),
        k=float(iqr(X) / iqr(R)),
        mx=float(quant(X, 0.5)),
        mr=float(quant(R, 0.5)),
        avg=c.mean(0).tolist(),
        sd=c.std(0).clip(min=1e-6).tolist(),
        v8=v8,
        spread=quant(a, [0, 0.1, 0.5, 0.9, 1]).tolist(),
    )


class Scale(nn.Module):
    def __init__(self, stats):
        super().__init__()
        for name in ("m", "b", "k", "mx", "mr", "avg", "sd"):
            self.register_buffer(name, torch.tensor(stats[name], dtype=torch.float32))
        for name in ("center", "width"):
            self.register_buffer(
                name, torch.tensor(stats["v8"][name], dtype=torch.float32)
            )

    def context(self, c, v):
        z = ((c - self.avg) / self.sd).clamp(-5, 5).view(-1, 4, 56)
        return z.masked_fill(~v.any(1)[..., None], 0).flatten(1)

    def direct(self, a):
        return self.mx + self.k * (a[:, 2] + a[:, 3] - self.mr)

    def fixed(self, a):
        return torch.logaddexp(a[:, 7], self.direct(a)) - math.log(2.0) + a[:, 4]

    def v8(self, a):
        r = a[:, 2] + a[:, 3]
        return (
            ((torch.stack((r, a[:, 0] - r), 1) - self.center) / self.width)
            .asinh()
            .mean(1)
        )

    def mix(self, a, w):
        return a[:, 0] + ((w - 1) * (a[:, 1:5] - self.m)).sum(1)


class Gate(nn.Module):
    def __init__(self, seed, row):
        super().__init__()
        self.u = nn.Parameter(torch.zeros(4))
        self.dynamic = row == "Adaptive"
        if self.dynamic:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.hidden = nn.Linear(224, 16)
                self.out = nn.Linear(16, 4, bias=False)
                nn.init.zeros_(self.out.weight)
        assert sum(p.numel() for p in self.parameters()) == (
            3668 if self.dynamic else 4
        )

    def forward(self, c, ok):
        logits = self.u.expand(c.shape[0], 4)
        if self.dynamic:
            logits = logits + self.out(F.gelu(self.hidden(c)))
        return (4 * logits.softmax(-1)).masked_fill(~ok[:, None], 1.0)


def hide(f, a, b):
    t = f.clone()
    t[..., a:b] = 0
    return t


def correction(head, flag, f, v, scale):
    r = head(hide(f, 1, 6) if flag[0] == "1" else f, v)
    return (scale.b * (r / scale.b).tanh() if flag[1] == "1" else r), r


def load(seed, name, part):
    d = ROOT / f"jobs/{seed}/{name}"
    meta = read(d / "done.json")
    assert digest(d / "final.pt") == meta["sha"] and meta["registration"] == digest(
        ROOT / "lock.json"
    )
    part.load_state_dict(
        torch.load(d / "final.pt", map_location="cpu", weights_only=True)
    )
    return part.cuda().requires_grad_(False).eval()


def frozen(seed):
    p = ROOT / f"cache/{seed}/H0/done.json"
    return Scale(read(p)["stats"]).cuda()


class Endpoint:
    def __init__(self, seed, name):
        assert name in STATES
        self.net = parent(seed)
        self.row, self.flag = name.split(".")
        self.scale = frozen(seed)
        self.gate = (
            load(seed, self.row, Gate(seed, self.row))
            if self.row in ("Adaptive", "Global")
            else None
        )
        self.head = (
            None
            if self.flag == "off"
            else (
                parent(seed, "D").head
                if name == D
                else load(seed, name, new_head(seed))
            )
        )

    @torch.no_grad()
    def __call__(self, x, valid=None, off=False):
        a, f, v, c = extract(self.net, x, valid)
        live = v.any((1, 2))
        h = a[:, 0]
        if self.gate is not None:
            h = self.scale.mix(a, self.gate(self.scale.context(c, v), live))
        if self.row == "Fixed":
            h = torch.where(live, self.scale.fixed(a), h)
        if not off and self.head is not None:
            h = h + correction(self.head, self.flag, f, v, self.scale)[0]
        return h
