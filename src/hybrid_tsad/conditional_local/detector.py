import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from .own import Own, LAGS, SCALES, normalize


def mlp(n, out):
    return nn.Sequential(nn.Linear(n, 64), nn.GELU(), nn.Linear(64, out))


def bands(n, x):
    f = torch.arange(n // 2 + 1, device=x.device) / n
    a = torch.stack(
        [f == 0, (f > 0) & (f <= 0.125), (f > 0.125) & (f <= 0.25), f > 0.25], 1
    ).float()
    return f, a / a.sum(0).clamp_min(1)


def shifted(x, end, n):
    return torch.stack([x[..., end - n - d : end - d] for d in LAGS], 2)


def statistics(x, v, time_only):
    y = x[..., 32:160]
    z = shifted(x, 160, 128).flatten(1, 2)
    a = v[..., 32:160].float()
    b = shifted(v, 160, 128).flatten(1, 2).float()
    count = a @ b.mT
    n = count.clamp_min(1)
    sy = y @ b.mT
    sz = a @ z.mT
    yy = (y.square() @ b.mT - sy.square() / n).clamp_min(0)
    zz = (a @ z.square().mT - sz.square() / n).clamp_min(0)
    yz = y @ z.mT - sy * sz / n
    gain = yz / zz.clamp_min(1e-5)
    residual = ((yy - yz * gain).clamp_min(0) / n).sqrt()
    rho = (yz / (yy * zz).clamp_min(1e-10).sqrt()).clamp(-1, 1)
    ok = (count >= 16) & (yy > 1e-5) & (zz > 1e-5)

    def blocks(t):
        h = t.unflatten(-1, (8, 16))
        if time_only:
            return torch.view_as_complex(
                F.pad(h, (1, 1)).unflatten(-1, (9, 2)).contiguous()
            )
        return torch.fft.rfft(h, norm="ortho")

    u, w = blocks(y), blocks(z)
    _, pool = bands(16, x)
    # same-bin inner products over aligned short blocks
    cross = u.permute(0, 3, 1, 2) @ w.permute(0, 3, 1, 2).mH
    real = cross.real.permute(0, 2, 3, 1) @ pool / 8
    imag = (
        torch.zeros_like(real)
        if time_only
        else cross.imag.permute(0, 2, 3, 1) @ pool / 8
    )
    stats = torch.stack([count / 128, rho, gain.tanh(), residual], -1)
    return (
        torch.cat(
            [
                stats.unsqueeze(-2).expand(-1, -1, -1, 4, -1),
                real[..., None],
                imag[..., None],
            ],
            -1,
        ),
        ok,
        residual,
    )


class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.point = nn.Linear(2, 64)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList([nn.Conv1d(64, 64, 3, dilation=d), nn.LayerNorm(64)])
                for d in (1, 2, 4, 8, 16)
            ]
        )

    def forward(self, x, v):
        h = self.point(torch.stack([x, v.float()], -1).flatten(0, -3))
        for conv, norm in self.blocks:
            y = conv(F.pad(h.mT, (2 * conv.dilation[0], 0))).mT
            h = h + norm(F.gelu(y))
        return h[:, -1].reshape(*x.shape[:-1], 64)


class Detector(nn.Module):
    def __init__(self, own=None, arm="full"):
        super().__init__()
        self.arm = arm
        self.own = own or Own()
        self.context = copy.deepcopy(self.own).requires_grad_(True)
        del self.context.head
        self.context.head = nn.Identity()
        self.own.requires_grad_(arm == "joint").eval()
        self.lag = nn.Embedding(7, 8)
        self.band = nn.Embedding(4, 8)
        self.edge = mlp(128 + 16 + 6, 1)
        self.local = Local()
        self.spec = mlp(5, 64)
        self.value = nn.Linear(128, 64)
        self.time = mlp(321, 1)
        self.freq = mlp(321, 2)
        self.compare = nn.Sequential(
            nn.Linear(64 * 7 + 14, 64),
            nn.GELU(),
            nn.LayerNorm(64),
            nn.Dropout(0.1),
            nn.Linear(64, 62),
        )
        self.proto = nn.Parameter(torch.randn(2, 8, 64))
        self.bias = nn.Parameter(torch.zeros(()))

    def train(self, mode=True):
        super().train(mode)
        self.own.eval()
        return self

    def graph(self, x, v, *, return_pairs=False, reader=None, prepared=None):
        B, C, _ = x.shape
        if prepared is None:
            _, h = self.context(x, v, 32)
            stats, ok, err = statistics(x, v, self.arm == "time")
        else:
            h, stats, ok, err = prepared
        read = self if reader is None else reader
        # Factor the first affine layer to avoid expanding both D64 histories.
        layer = read.edge[0]
        wr, ws, wl, wb, wt = layer.weight.split([64, 64, 8, 8, 6], 1)
        r = F.linear(h, wr)[:, :, None, None, :]
        s = F.linear(h, ws)[:, :, None, :] + F.linear(read.lag.weight, wl)
        hidden = (
            r + s.flatten(1, 2)[:, None, :, None, :] + F.linear(read.band.weight, wb)
        )
        score = read.edge[2](F.gelu(hidden + F.linear(stats, wt, layer.bias))).squeeze(
            -1
        )
        legal = ok & ~torch.eye(C, device=x.device, dtype=torch.bool).repeat_interleave(
            7, 1
        )
        if self.arm == "uniform":
            score = torch.zeros_like(score)
        weights = score.masked_fill(~legal[..., None], -torch.inf)
        null = ~legal.any(-1)
        weights = (
            weights.masked_fill(null[..., None, None], 0).softmax(2) * legal[..., None]
        )
        graph = weights, legal.float().mean(-1), (weights.mean(-1) * err).sum(-1)
        return (*graph, stats, legal) if return_pairs else graph

    def spectral(self, z, v, n, f, pool):
        vis = v.float().mean(-1, True).expand_as(z[..., 0])
        token = self.spec(
            torch.stack(
                [
                    z[..., 0],
                    z[..., 1],
                    f.expand_as(vis),
                    torch.full_like(vis, n / 32),
                    vis,
                ],
                -1,
            )
        )
        return pool.T @ token

    def transform(self, x):
        if self.arm == "time":
            return F.pad(x, (1, 1)).unflatten(-1, (-1, 2))
        return torch.view_as_real(torch.fft.rfft(x.contiguous(), norm="ortho"))

    def scale(self, x, v, A, support, difficulty, n):
        own, h = self.own(x, v, n)
        q = shifted(x, 192, n)
        valid = shifted(v, 192, n)
        f, pool = bands(n, x)
        present = pool.sum(0) > 0
        t = self.local(q, valid)
        z = self.spectral(self.transform(q), valid, n, f, pool)
        val = (
            self.value(torch.cat([t.unsqueeze(-2).expand_as(z), z], -1))
            * present[:, None]
            * valid.any(-1)[..., None, None]
        )
        state = torch.einsum("bcsf,bsfd->bcfd", A, val.flatten(1, 2))
        cond = torch.cat([h, state.flatten(-2)], -1)

        def coords(p):
            return torch.cat(
                [
                    cond.unsqueeze(-2).expand(*cond.shape[:-1], len(p), -1),
                    p.expand(*cond.shape[:-1], -1)[..., None],
                ],
                -1,
            )

        mu = own + self.time(coords(torch.linspace(-1, 0, n, device=x.device))).squeeze(
            -1
        )
        delta = self.freq(coords(f))
        if self.arm != "time":
            delta = delta * torch.stack([torch.ones_like(f), (f > 0) & (f < 0.5)], -1)
        freq = self.transform(own) + delta
        y = x[..., -n:]
        mask = v[..., -n:]
        a = (y - own) * mask
        b = (y - mu) * mask
        spectral = self.spectral(self.transform(y) - freq, mask, n, f, pool)
        both = self.local(
            torch.stack([a, b], 2), mask.unsqueeze(2).expand(-1, -1, 2, -1)
        ).flatten(-2)
        amp = b.abs().mean(-1)
        aux = torch.stack(
            [
                a.mean(-1),
                b.mean(-1),
                a[..., -1],
                b[..., -1],
                a.abs().mean(-1),
                amp,
                b.sign().mean(-1),
                (mu - own).mean(-1),
                support,
                difficulty,
                mask.float().mean(-1),
                mask[..., -1],
                torch.full_like(amp, n / 32),
                y[..., -1],
            ],
            -1,
        )
        e = self.compare(torch.cat([t[:, :, 0], both, spectral.flatten(-2), aux], -1))
        e = torch.cat([e, amp[..., None], torch.ones_like(amp[..., None])], -1)
        return e, mu, freq

    def forward(self, x, observed):
        x, v, scale = normalize(x, observed)
        A, s, d = self.graph(x, v)
        rows = [self.scale(x, v, A, s, d, n) for n in SCALES]
        e = torch.stack([r[0] for r in rows], 2)
        logits = (
            torch.einsum(
                "bcld,kmd->bclkm",
                F.normalize(e, dim=-1),
                F.normalize(self.proto, dim=-1),
            )
            / 0.1
        )
        cls = logits.logsumexp(-1) - math.log(8)
        local = cls[..., 1] - cls[..., 0]
        system = local.flatten(1).logsumexp(1) - math.log(local.size(1) * 4) + self.bias
        return dict(
            local=local,
            system=system,
            e=e,
            A=A.unflatten(2, (-1, 7)),
            rows=rows,
            x=x,
            v=v,
            scale=scale,
        )
