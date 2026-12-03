"""Real observation density with a history-conditioned fractional spectral precision."""

import math

import torch
from torch import nn
from torch_frft.dfrft_module import _get_dfrft_evecs, _dfrft_index


class FractionalDensity(nn.Module):
    horizon = 8
    history = 64

    def __init__(
        self, arm="adaptive", width=24, split_precision=False, aligned_mean=False
    ):
        super().__init__()
        if arm not in (
            "adaptive",
            "time",
            "fourier",
            "isotropic",
            "fine",
            "immediate",
            "self",
        ):
            raise ValueError(arm)
        self.split_precision = split_precision
        self.aligned_mean = aligned_mean
        self.arm = arm
        self.register_buffer(
            "basis", _get_dfrft_evecs(8, approx_order=2, device="cpu").real.float()
        )
        self.register_buffer("modes", _dfrft_index(8).float())
        self.order = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 1))
        self.token = nn.Sequential(nn.Linear(18, width), nn.LayerNorm(width), nn.GELU())
        self.coord = nn.Parameter(torch.randn(3, 3, width) * 0.02)
        self.qkv = nn.Linear(width, 3 * width)
        self.own = nn.Parameter(torch.ones(()))
        self.decode = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 16)
        )

        if split_precision:
            self.noise_slope = nn.Parameter(torch.zeros(()))
            self.tau_offset = nn.Linear(2 * width, 1)
            nn.init.zeros_(self.tau_offset.weight)
            nn.init.zeros_(self.tau_offset.bias)

    def transform(self, order):
        phase = -math.pi / 2 * order.reshape(-1, 1) * self.modes
        return tuple(
            (self.basis * v[:, None, :]) @ self.basis.T
            for v in (phase.cos(), phase.sin())
        )

    def encoded(self, hist, order_override=None):
        # B,C,64; centering uses observed history only.
        m = hist.mean(-1, keepdim=True)
        s = (hist.var(-1, correction=0, keepdim=True) + 0.01).sqrt()
        z = (hist - m) / s
        summary = torch.cat(
            (
                m.asinh(),
                s.log(),
                z[:, :, -8:].mean(-1, keepdim=True),
                z.diff().abs().mean(-1, keepdim=True),
            ),
            dim=-1,
        )
        order = 0.05 + 0.90 * self.order(summary.mean(1)).sigmoid()
        if self.arm in ("time", "fourier"):
            order = torch.full_like(order, float(self.arm == "fourier"))
        if order_override is not None:
            if self.arm != "adaptive":
                raise ValueError(
                    "The source-mean intervention applies only to the adaptive parent"
                )
            order = torch.full_like(order, order_override)
        re, im = self.transform(order)
        patches, coords = [], []
        for i, n in enumerate((8, 16, 32)):
            if self.arm == "fine" and i > 0:
                continue
            for j, lag in enumerate((0, 4, 8)):
                if self.arm == "immediate" and j > 0:
                    continue
                end = 64 - lag
                patches.append(
                    z[:, :, end - n : end].unflatten(-1, (8, n // 8)).mean(-1)
                )
                coords.append(self.coord[i, j])
        patch = torch.stack(patches, 2)
        b, c, k, _ = patch.shape
        flat = patch.reshape(b, c * k, 8)
        real_tokens, imag_tokens = (
            (flat, torch.zeros_like(flat))
            if getattr(self, "time_tokens", False)
            else (flat @ re.mT, flat @ im.mT)
        )
        tokens = torch.cat((real_tokens, imag_tokens), -1).reshape(b, c, k, 16)
        level = summary[:, :, :2].unsqueeze(2).expand(-1, -1, k, -1)
        enc = self.token(torch.cat((tokens, level), -1)) + torch.stack(coords)
        q, key, val = self.qkv(enc).chunk(3, -1)
        logits = q[:, :, 0] @ key.flatten(1, 2).mT / math.sqrt(q.shape[-1])
        logits = logits.reshape(b, c, c, k)
        eye = torch.eye(c, device=hist.device, dtype=torch.bool)[None, :, :, None]
        logits = logits + self.own * eye
        if self.arm == "self":
            logits = logits.masked_fill(~eye, -torch.inf)
        ctx = logits.flatten(2).softmax(-1) @ val.flatten(1, 2)
        return torch.cat((enc[:, :, 0], ctx), -1), s, re, im, order

    def distribution(self, hist, order_override=None):
        encoded, s, re, im, order = self.encoded(hist, order_override)
        loc, spec = self.decode(encoded).chunk(2, -1)
        mean = hist[:, :, -1:] + s * loc
        if self.arm == "isotropic":
            spec = spec.mean(-1, keepdim=True).expand_as(spec)
        weights = (3 * (spec / 3).tanh()).exp()
        # Real restriction of the complex Hermitian precision, not a complex-data likelihood.
        precision = sum(
            torch.einsum("bki,bck,bkj->bcij", mat, weights, mat) for mat in (re, im)
        )
        if self.split_precision or self.aligned_mean:
            from .revision_relation import relation

            aligned, gate, risk, _ = getattr(self, "estimate_relation", relation)(hist)
            if self.aligned_mean:
                mean = (1 - gate) * mean + gate * aligned
            if self.split_precision:
                log_geo = torch.linalg.slogdet(precision).logabsdet / 8
                signal = torch.log(s.square() / (risk + 1e-8 * s.square()))
                offset = self.tau_offset(encoded)
                log_tau = (
                    log_geo
                    + (
                        self.noise_slope * gate.square() * signal.clamp(-10, 10)
                        + offset
                    ).squeeze(-1)
                ).clamp(-10, 10)
                precision = precision * (log_tau - log_geo).exp()[:, :, None, None]
        if hasattr(self, "normal_mean"):
            mean = self.normal_mean(hist, mean)
        return mean, s, precision, order

    def forward(self, window, order_override=None):
        hist, y = window.transpose(1, 2).split((64, 8), dim=-1)
        mu, s, p, order = self.distribution(hist, order_override)
        r = (y - mu) / s
        pr = (p @ r.unsqueeze(-1)).squeeze(-1)
        logdet = 2 * torch.linalg.cholesky(p).diagonal(dim1=-2, dim2=-1).log().sum(-1)
        stats = torch.stack(
            (
                (r * pr).sum(-1),
                pr.sum(-1),
                p.sum((-2, -1)),
                logdet,
                s.squeeze(-1).log(),
            ),
            -1,
        )
        return stats, order


def nll(stats):
    return (stats[..., 0] - stats[..., 3]) / 16 + stats[..., 4]
