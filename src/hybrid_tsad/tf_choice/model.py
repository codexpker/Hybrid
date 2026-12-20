"""A single bounded selector on two fixed, centered C-Z corrections."""

import torch
from torch import nn
from torch.nn import functional as N
from ..tf_adaptive import model as old
from ..tf_five.model import new_head
from .plan import ROOT, read, digest, STATES, L


def context(scale, c, v):
    return scale.context(c, v).view(-1, 4, 2, 28)[..., 6:28].flatten(1)


def hidden(c, start, stop):
    out = c.view(-1, 4, 2, 22).clone()
    out[..., start:stop] = 0
    return out.flatten(1)


def routes(scale, head, a, f, v, c):
    h = a[:, 0]
    live = v.any((1, 2))
    fixed = torch.where(live, scale.fixed(a), h)
    local = h + old.correction(head, "11", f, v, scale)[0]
    return torch.stack((fixed, local, h), 1), context(scale, c, v), live


def centered(paths, m):
    f, l, _ = paths.unbind(-1)
    return l - m[1], (f - m[0]) - (l - m[1])


def score(paths, m, q, live):
    l, gap = centered(paths, m)
    return torch.where(live, m[2] + l + q * gap, paths[:, 2])


class Selector(nn.Module):
    def __init__(self, k, name):
        super().__init__()
        self.u = nn.Parameter(torch.zeros(()))
        self.contextual = name.startswith("Context.")
        if self.contextual:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(k)
                self.first = nn.Linear(176, 8)
                self.last = nn.Linear(8, 1, bias=False)
                nn.init.zeros_(self.last.weight)
        assert sum(p.numel() for p in self.parameters()) == (
            1425 if self.contextual else 1
        )

    def forward(self, c):
        u = self.u.expand(c.size(0))
        if self.contextual:
            u = u + self.last(N.gelu(self.first(c))).squeeze(1)
        return u


def center(k):
    return torch.tensor(
        read(ROOT / f"cache/{k}/done.json")["centers"],
        device="cuda",
        dtype=torch.float32,
    )


def load(k, name):
    d = ROOT / f"jobs/{k}/{name}"
    r = read(d / "done.json")
    assert r["sha"] == digest(d / "final.pt") and r["lock"] == digest(
        ROOT / "lock.json"
    )
    net = Selector(k, name)
    net.load_state_dict(
        torch.load(d / "final.pt", map_location="cpu", weights_only=True)
    )
    return net.cuda().eval().requires_grad_(False)


class Endpoint:
    def __init__(self, seed, name):
        assert name in STATES + ["half"]
        self.net = old.parent(seed)
        self.scale = old.frozen(seed)
        self.head = old.load(seed, L, new_head(seed))
        self.m = center(seed)
        self.gate = None if name == "half" else load(seed, name)

    @torch.no_grad()
    def __call__(self, x, mask=None):
        p, c, v = routes(self.scale, self.head, *old.extract(self.net, x, mask))
        q = self.gate(c).sigmoid() if self.gate is not None else 0.5
        return score(p, self.m, q, v)
