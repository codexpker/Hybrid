"""Frozen C-Z forward with exact pre-pool prototype. No L or gate at inference."""

import torch
from torch import nn

from ..tf_adaptive import model as old
from .plan import ROOT, STATES, digest, read


class Local(nn.Module):
    def __init__(self, k):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(k)
            self.layers = nn.Sequential(nn.Linear(26, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.layers[-1].weight)
            nn.init.zeros_(self.layers[-1].bias)
        assert sum(t.numel() for t in self.parameters()) == 897

    def forward(self, f, v, b):
        ok = v & (f[..., 11] > 0)
        y = self.layers(f[..., 6:32].masked_fill(~ok[..., None], 0)).squeeze(-1)
        return (b * (y / b).tanh()).masked_fill(~ok, 0)


def reduce(p, d, v, aligned=True):
    live = v.any((1, 2))
    z = p if aligned else torch.zeros_like(p)
    z = z.masked_fill(~v, -torch.inf).masked_fill(~live[:, None, None], 0)
    return (
        (z + d.masked_fill(~v, 0)).flatten(1).logsumexp(1) - z.flatten(1).logsumexp(1)
    ).masked_fill(~live, 0)


def fixed(a, v, scale):
    return torch.where(v.any((1, 2)), scale.fixed(a), a[:, 0])


from ..tf_five.model import local_inputs
from ..tf_pool.scores import add, combine, weak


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
        net.w[0] * z[0, ..., 0],
    )


def load(k, name):
    d = ROOT / f"jobs/{k}/{name}"
    r = read(d / "done.json")
    assert r["sha"] == digest(d / "final.pt") and r["lock"] == digest(
        ROOT / "lock.json"
    )
    net = Local(k)
    net.load_state_dict(
        torch.load(d / "final.pt", map_location="cpu", weights_only=True)
    )
    return net.cuda().eval().requires_grad_(False)


class Endpoint:
    def __init__(self, seed, name):
        assert name in STATES + ["off"]
        self.net = old.parent(seed)
        self.scale = old.frozen(seed)
        self.head = load(seed, name) if name != "off" else None
        self.aligned = name.startswith("Aligned")

    @torch.no_grad()
    def __call__(self, x, mask=None):
        a, f, v, p = extract(self.net, x, mask)
        h = fixed(a, v, self.scale)
        if self.head is None:
            return h
        return h + reduce(p, self.head(f, v, self.scale.b), v, self.aligned)
