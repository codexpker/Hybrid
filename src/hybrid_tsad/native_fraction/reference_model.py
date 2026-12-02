"""Causal affine credibility and a normal-regime constraint on the predicted block mean."""

import sys
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from .model import FractionalDensity
from .train import batches, fit, normal_groups, digest

OUT = Path("results/native_normal_reference_v2")
ARMS = {
    "protected": ("adaptive", False, True),
    "full": ("adaptive", True, True),
    "time": ("time", True, True),
    "fourier": ("fourier", True, True),
    "anchor": ("adaptive", True, False),
}


def affine(h, require_range=True):
    x, y = h[..., :32], h[..., 8:40]
    xc, yc = x - x.mean(-1, True), y - y.mean(-1, True)
    var = xc.square().mean(-1)
    cov = yc @ xc.mT / 32
    slopes = cov / (var[:, None] + 1e-6)
    errors = yc.square().mean(-1, True) - slopes * cov
    idx = errors.argmin(-1, True)
    unique = torch.ones_like(idx, dtype=torch.bool)
    if h.shape[1] > 1:
        best = errors.topk(2, largest=False).values
        unique = (best[..., 1:] - best[..., :1]) > 1e-6 * (
            1 + yc.square().mean(-1, True)
        )
    xs = h.gather(1, idx.expand(-1, -1, 64))
    raw = xs[..., :32]
    slope = slopes.gather(-1, idx)
    centered = xs - raw.mean(-1, True)
    pred = y.mean(-1, True) + slope * centered
    risk = (pred[..., 32:56] - h[..., 40:]).square().mean(-1, True)
    base = (
        (h[..., 40:] - h[..., [39, 47, 55]].repeat_interleave(8, -1))
        .square()
        .mean(-1, True)
    )
    leverage = 1 / 32 + centered[..., -8:].square() / (
        raw.var(-1, correction=0, keepdim=True) * 32 + 32e-6
    )
    train_error = (pred[..., :32] - y).square().sum(-1, True) / 30
    uncertainty = torch.maximum(train_error, risk) * (1 + leverage.amax(-1, True))
    support = (
        (xs[..., -8:] >= raw.amin(-1, True)) & (xs[..., -8:] <= raw.amax(-1, True))
    ).all(-1, True)
    gate = (1 - uncertainty / (base + 1e-8)).clamp(0, 1) * unique
    if require_range:
        gate = gate * support
    return (
        pred[..., -8:],
        gate,
        uncertainty,
        idx,
        slope,
        raw.amin(-1, True),
        raw.amax(-1, True),
        leverage.amax(-1, True),
        risk,
        support,
    )


class NormalReference(FractionalDensity):
    def __init__(self, arm="adaptive", anchor=True, protect=True):
        super().__init__(arm, split_precision=True, aligned_mean=True)
        self.anchor = anchor
        self.protect = protect
        self.register_buffer("cuts", torch.zeros(3))
        self.register_buffer("bounds", torch.zeros(4, 2))

    def estimate_relation(self, h):
        if self.protect:
            return affine(h)[:4]
        from .revision_relation import relation

        return relation(h)

    def normal_mean(self, h, mu):
        if not self.anchor:
            return mu
        ls = (h.var(-1, correction=0) + 0.01).log() / 2
        bounds = self.bounds[torch.bucketize(ls.contiguous(), self.cuts)]
        center = mu.mean(-1)
        return mu + (center.clamp(bounds[..., 0], bounds[..., 1]) - center)[..., None]


@torch.no_grad()
def initialize(net, groups):
    rng = np.random.default_rng(29180)
    panel = []
    for _ in range(32):
        for w in batches(groups, rng, 32):
            z = w.transpose(1, 2)
            ids = torch.as_tensor(
                rng.integers(z.shape[1], size=(len(z), 32)), device=z.device
            )
            z = z.gather(1, ids[..., None].expand(-1, -1, 72))
            panel.append(
                torch.stack(
                    (
                        (z[..., :64].var(-1, correction=0) + 0.01).log() / 2,
                        z[..., 64:].mean(-1),
                    ),
                    -1,
                ).reshape(-1, 2)
            )
    ls, dc = torch.cat(panel).T
    net.cuts.copy_(
        torch.quantile(ls, torch.tensor([0.25, 0.5, 0.75], device=ls.device))
    )
    bins = torch.bucketize(ls.contiguous(), net.cuts)
    for i in range(4):
        vals = dc[bins == i]
        if len(vals) < 32:
            vals = dc
        net.bounds[i].copy_(
            torch.quantile(vals, torch.tensor([0.005, 0.995], device=ls.device))
        )


@lru_cache(16)
def parent(v, seed, domain="source", init="fresh"):
    if v == "old":
        from .revision import parent as old

        return old("full", seed, domain, init)
    arm, anchor, protect = ARMS[v]
    torch.manual_seed(seed)
    net = NormalReference(arm, anchor, protect).cuda().eval()
    folder = OUT / "models" / domain / f"{v}_{seed}_{init}"
    sha = digest(folder / "selected.pt")
    assert sha == json.loads((folder / "receipt.json").read_text())["sha256"]
    net.load_state_dict(torch.load(folder / "selected.pt", weights_only=True))
    return net, sha


if __name__ == "__main__":
    domain = sys.argv[1]
    groups = normal_groups(domain)
    for item in sys.argv[2:]:
        v, seed, init = item.split(":")
        arm, anchor, protect = ARMS[v]
        fit(
            groups,
            arm,
            int(seed),
            domain,
            init,
            root=OUT,
            variant=v,
            options=dict(anchor=anchor, protect=protect),
            model_factory=NormalReference,
            initialize_reference=initialize,
        )
