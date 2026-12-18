"""Only the comparator changes. Scale/forward follow ef10ae0."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from ..conditional_local.detector import Detector as Base, shifted, bands
from ..conditional_local.own import SCALES, normalize


def fixed_features(raw, valid, mean, scale, a, b):
    n = a.size(-1)
    y = raw[..., -n:]
    v = valid[..., -n:]
    avg = y.sum(-1, True) / v.sum(-1, True).clamp_min(1)
    delta = (avg - mean) * v.any(-1, True)
    series = torch.stack([y, a * scale, b * scale, v.float()], -2)
    points = F.pad(series, (32 - n, 0)).flatten(-2)
    return torch.cat(
        [points, mean, scale, avg, delta, mean.abs(), avg.abs(), delta.abs()], -1
    ).asinh()


class Detector(Base):
    def __init__(self):
        super().__init__()
        self.compare[0] = nn.Linear(self.compare[0].in_features + 135, 64)
        self.compare[-1] = nn.Linear(64, 60)

        self.response = None
        self.outgoing = None

    def prepare(self, x, v, n):
        own, h = self.own(x, v, n)
        q = shifted(x, 192, n)
        valid = shifted(v, 192, n)
        f, pool = bands(n, x)
        present = pool.sum(0) > 0
        t = self.local(q, valid)
        z = self.spectral(self.transform(q), valid, n, f, pool)
        return own, h, t, z, f, pool, present, valid

    def scale(
        self,
        x,
        v,
        A,
        support,
        difficulty,
        n,
        raw,
        mean,
        scale,
        ref=None,
        outgoing_delta=None,
        capture=None,
        *,
        prepared=None,
        replacement=None,
        reader=None,
        predict_only=False,
        details=None,
    ):
        if prepared is None:
            prepared = self.prepare(x, v, n)
        own, h, t, z, f, pool, present, valid = prepared
        if replacement is not None:
            own = (replacement - mean) / scale
        value = self.value if reader is None else reader.value
        val = (
            value(torch.cat([t.unsqueeze(-2).expand_as(z), z], -1))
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
        if predict_only:
            return own, mu, freq
        if details is not None:
            details.append((own, mu, freq))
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
        fixed = fixed_features(raw, v, mean, scale, a, b)
        inputs = torch.cat([t[:, :, 0], both, spectral.flatten(-2), aux, fixed], -1)
        if ref is None:
            e = self.compare(inputs)
        else:
            e = self.compare[0](inputs) + self.response(ref, n)
            if capture is not None:
                capture.append(e)
            if outgoing_delta is not None:
                e = e + outgoing_delta
            e = self.compare_tail(e)
        e = torch.cat(
            [
                e,
                raw[..., -1:].asinh(),
                mean.asinh(),
                amp[..., None],
                torch.ones_like(amp[..., None]),
            ],
            -1,
        )
        return e, mu, freq

    def compare_tail(self, e):
        for i in range(1, len(self.compare)):
            e = self.compare[i](e)
        return e

    def forward(self, x, observed):
        return self._run(x, observed)

    def _run(self, x, observed, *, alternate=None, diagnostic=False, capture=None):
        raw = x
        x, v, scale = normalize(raw, observed)
        raw = raw.masked_fill(~v, 0)
        mean = raw[..., :160].sum(-1, True) / v[..., :160].sum(-1, True).clamp_min(1)
        ref = None
        if self.response is None:
            A, s, d = self.graph(x, v)
        else:
            from ..conditional_response.features import reference

            A, s, d, stats, legal = self.graph(x, v, return_pairs=True)
            ref = reference(raw, v, stats, legal, alternate)
        delta = [None] * len(SCALES)
        inputs = None
        if self.outgoing is not None:
            # The parent swap diagnostic only intervenes on the incoming comparison.
            current = ref if alternate is None else reference(raw, v, stats, legal)
            inputs, delta = self.outgoing(current)
        rows = [
            self.scale(x, v, A, s, d, n, raw, mean, scale, ref, change, capture)
            for n, change in zip(SCALES, delta)
        ]
        e = torch.stack([r[0] for r in rows], 2)
        local, system = self.classify(e)
        result = dict(
            local=local,
            system=system,
            e=e,
            A=A.unflatten(2, (-1, 7)),
            rows=rows,
            x=x,
            v=v,
            scale=scale,
        )
        if inputs is not None:
            result.update(outgoing=inputs, delta=delta)
        if diagnostic:
            return result, ref
        return result

    def classify(self, e):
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
        return local, system
