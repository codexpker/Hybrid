"""Reuse selected and already aligned incoming edges. No recursive messages."""

import torch
from torch import nn
from ..conditional_response.features import features
from ..conditional_local.own import SCALES


def pooled(ref, mode):
    assert mode in ("H", "F")
    if mode == "H":
        ref = ref._replace(u=torch.zeros_like(ref.u), z=-ref.w)
    # k=0 is represented by a masked-out gather from the first slot.
    bank = torch.stack([features(ref, k, True) for k in SCALES], 2)
    rho, coverage = ref.levels[..., 6:8].unbind(-1)
    ks = 4 << torch.arange(4, device=ref.lag.device)
    due = (ks - ref.lag[..., None]).clamp_min(0)
    count = (due[..., None] >= ks).sum(-1)
    selected = (count - 1).clamp_min(0)
    used = torch.where(count > 0, ks[selected], 0)
    x = bank.gather(2, selected[..., None].expand(-1, -1, -1, 92))
    weight = (ref.ok * rho.square() * coverage)[..., None] * (used > 0) * x[..., 8]
    c = weight.shape[1]
    # Independent per batch, receiver and scale. Each receiver has only one sender.
    dest = torch.arange(c, device=weight.device)
    routing = (ref.sender[:, :, None] == dest).float().mT

    def reduce(a):
        return (routing @ a.flatten(2)).unflatten(2, a.shape[2:])

    denom = reduce(weight)
    grouped = reduce(x * weight[..., None]) / denom.clamp_min(1)[..., None]
    zero = reduce(weight * (ref.lag == 0)[..., None]) > 0
    positive = reduce(weight * (ref.lag > 0)[..., None]) > 0
    return grouped, zero, positive, due, used, weight


class Outgoing(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.weight = nn.Parameter(torch.zeros(64, 92))

    def project(self, g):
        return nn.functional.linear(g, self.weight)

    def forward(self, ref):
        g = pooled(ref, self.mode)[0]
        return g, self.project(g).unbind(2)
