"""Local, source-scaled evidence and a single bounded correction to native disagreement."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .unified_lag import LAGS
from .unified_lag_edge_cached import history_slopes


def matrices(windows, slope):
    seq = windows[:, 1:] + slope[:, None] * (windows[:, 1:] - windows[:, :-1])
    ends = seq.shape[1] + torch.tensor([-196, -164, -132, -100, 0], device=seq.device)
    index = ends[:, None] + torch.arange(-16, 0, device=seq.device)
    raw = seq[:, index]

    def unit(values):
        v = values - values.mean(2, keepdim=True)
        return v * (v.square().sum(2, keepdim=True) + 0.001).rsqrt()

    a = unit(raw)
    return [a.transpose(2, 3) @ unit(seq[:, index - l]) for l in LAGS], raw


def local_inputs(windows, slope, floors):
    mats, raw = matrices(windows, slope)
    B, C = windows.shape[0], windows.shape[-1]
    idx = torch.arange(C, device=windows.device)
    off = (idx[:, None] != idx[None]).nonzero()

    def token(kind, lag, m, s, d, q, level, spread):
        attrs = F.one_hot(torch.tensor(kind, device=m.device), 3).to(m).expand(*m.shape, 3)
        ls = m.new_zeros((*m.shape, 3))
        if lag is not None:
            ls[..., lag] = 1.0
        return torch.cat(
            [
                attrs,
                ls,
                torch.stack((m, s, d.asinh(), d.abs().asinh(), q, level.asinh(), spread), -1).clamp(
                    -12, 12
                ),
            ],
            -1,
        )

    tokens = []
    recv = []
    send = []
    gates = []
    for j, mat in enumerate(mats):
        past = mat[:, :4]
        m = past.mean(1)
        s = past.std(1, correction=0)
        d = (mat[:, -1] - m) / (s.square() + floors[j].square()).sqrt()
        q = m.abs() - s
        v = [a.diagonal(dim1=-2, dim2=-1) for a in (m, s, d, q)]
        zero = torch.zeros_like(v[0])
        tokens.append(token(0, j, *v, zero, zero))
        recv.append(idx.expand(B, -1))
        send.append(recv[-1])
        gates.append(torch.ones_like(zero))
        selected = q[:, off[:, 0], off[:, 1]].topk(math.ceil(0.1 * len(off))).indices
        edges = off[selected]
        r, t = edges.unbind(-1)
        b = torch.arange(B, device=m.device)[:, None]
        v = [a[b, r, t] for a in (m, s, d, q)]
        zero = torch.zeros_like(v[0])
        tokens.append(token(1, j, *v, zero, zero))
        recv.append(r)
        send.append(t)
        gates.append(v[-1].clamp(0, 1))
    past = raw[:, :4].flatten(1, 2)
    mu = past.mean(1)
    sig = (past.var(1, correction=0) + 1e-4).sqrt()
    cur = raw[:, -1]
    lv = (cur.mean(1) - mu) / sig
    spread = ((cur.var(1, correction=0) + 1e-4).sqrt() / sig).log()
    zero = torch.zeros_like(lv)
    tokens.append(token(2, None, zero, zero, zero, zero, lv, spread))
    recv.append(idx.expand(B, -1))
    send.append(recv[-1])
    gates.append(torch.ones_like(zero))
    return torch.cat(tokens, 1), torch.cat(recv, 1), torch.cat(send, 1), torch.cat(gates, 1)


class EvidenceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(13, 16), nn.GELU(), nn.Linear(16, 8), nn.Tanh())
        self.output = nn.Linear(8, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def embed(self, features, channels):
        x, receiver, _, gate = features
        h = self.encoder(x) * gate[..., None]
        # Receiver-normalized means for each lag and kind, empty neighborhoods give zero.
        pooled = []
        cross_count = math.ceil(0.1 * channels * (channels - 1))
        cursor = 0
        self_sum = cross_sum = None
        for _ in LAGS:
            v = h[:, cursor : cursor + channels]
            cursor += channels
            self_sum = v if self_sum is None else self_sum + v
            v = h[:, cursor : cursor + cross_count]
            idx = receiver[:, cursor : cursor + cross_count]
            cursor += cross_count
            acc = v.new_zeros((len(v), channels, 8)).scatter_add(1, idx[..., None].expand_as(v), v)
            count = v.new_zeros((len(v), channels)).scatter_add(
                1, idx, torch.ones_like(idx, dtype=v.dtype)
            )
            acc = acc / count.clamp_min(1)[..., None]
            cross_sum = acc if cross_sum is None else cross_sum + acc
        own = self_sum / 3 + h[:, cursor:]
        for v in ((own + cross_sum / 3) / 3, own / 3):
            pooled.append((torch.logsumexp(2 * v, 1) - math.log(channels)) / 2)
        return h, pooled[0], pooled[1]

    def delta(self, embedding, cap):
        return cap * self.output(embedding).squeeze(-1).tanh()


def embedding(net, head, windows, floors):
    slope = history_slopes(net, windows[:, :-100])
    x = local_inputs(windows, slope, floors)
    return head.embed(x, windows.shape[-1])[1:]
