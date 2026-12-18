"""One system score per endpoint. All reductions are within each window."""

import math
import torch
from ..tf_multiscale.readout import adjusted, system
from .model import STATES, SCALES

TF = "T0.raw"
PRIMARY = (
    TF,
    "T0.Res4",
    "AR16.ResMS",
    "AR16.Res16",
    "A0",
    "A1",
    "B0",
    "B1",
    "B2",
    "B2-end",
    "B3",
)
CONTROLS = (
    "back16",
    "backOther",
    "noOwn",
    "noJoint",
    "noBoth",
    "B1Pool",
    "L32",
    "error32",
)
DIAG = (
    "W",
    "W1",
    "T0.own",
    "T0.joint",
    "AR-MS.own",
    "AR-MS.joint",
    "back32.own",
    "back32.joint",
)
ALL = PRIMARY + CONTROLS + DIAG


def evidence(z, mask, rho, lengths=SCALES, local=False):
    z = z.masked_fill(~mask, 0)
    k = torch.stack([mask[..., -n:].sum(-1) for n in lengths], -1).float()
    t = torch.stack([z[..., -n:].sum(-1) for n in lengths], -1) / k.clamp_min(1).sqrt()
    frac = torch.stack([k[..., j] / n for j, n in enumerate(lengths)], -1)
    w = rho.square()[..., None] * frac
    u = torch.logaddexp(t, -t) - math.log(2) - 0.5

    def reduce(w, u):
        ok = (w > 0).any(-1, True)
        # Safe all-empty sentinel before either log reduction, also in CUDA graphs.
        logw = torch.where(ok, w, 1.0).log()
        g = (logw + u).logsumexp(-1) - logw.logsumexp(-1)
        return (g * 0.5).tanh().masked_fill(~ok.squeeze(-1), 0)

    out = reduce(w.flatten(1), u.flatten(1))
    return (out, reduce(w, u)) if local else out


def weak(ref, local=False):
    return tuple(
        evidence(ref.z, ref.mask & ref.ok[..., None], ref.levels[..., 6], ns, local)
        for ns in (SCALES, (1,))
    )


def combine(z, w, bias, pool, kind="ResMS"):
    q = adjusted(z, w, kind)
    if not pool:
        return system(q, bias), q, None
    proto = (w[0] * z[..., 0]).flatten(1).logsumexp(1) - math.log(z.shape[1] * 4)
    eo = z[..., 1].abs().mean((1, 2))
    ej = z[..., 2].abs().mean((1, 2))
    a = w[2] * eo.asinh()
    b = w[3] * ej.asinh()
    return proto + w[1] + a + b + bias, q, (proto, eo, ej, a, b)


def add(s, g, w):
    return s + g * w


def hybrid(a, t, replace):
    return torch.stack(
        [t[:, :, j] if n in replace else a[:, :, j] for j, n in enumerate(SCALES)], 2
    )


def paths(z):
    d = dict(zip(STATES, z, strict=True))
    d["back32"] = hybrid(d["AR-MS"], d["T0"], (32,))
    return d


def spec(name):
    if name.startswith("T0"):
        return "T0", False, "Res4"
    if name.startswith("AR16"):
        return "AR16", False, name.split(".")[1]
    return (
        ("AR-MS" if name.startswith("A") else "back32"),
        name in ("A1", "B2"),
        "ResMS",
    )


class Engine:
    def __init__(self, bias, doc):
        self.bias = bias
        self.w = {
            k: torch.tensor(v, device=bias.device) for k, v in doc["weights"].items()
        }
        self.g = doc["gamma"]
        for name, indices in [("noOwn", [2]), ("noJoint", [3]), ("noBoth", [2, 3])]:
            w = self.w["B2"].clone()
            w[indices] = 0
            self.w[name] = w

    def __call__(self, z, weak_values, local=False):
        d = paths(z)
        a, t, b = d["AR-MS"], d["T0"], d["back32"]
        sy, lo, comp = {}, {}, {}

        def put(name, value):
            s, q, c = value
            sy[name] = s
            if local:
                lo[name] = q.logsumexp(-1) - math.log(4)
            if c is not None and name in ("A1", "B2"):
                for k, x in zip(("proto", "Eo", "Ej", "bo", "bj"), c):
                    comp[name + "." + k] = x

        put(TF, (system(t[..., 0].contiguous(), self.bias), t[..., 0], None))
        for name in PRIMARY[1:-2]:
            key, pool, kind = spec(name)
            put(
                name,
                combine(
                    d[key],
                    self.w["A0" if name == "B0" else name],
                    self.bias,
                    pool,
                    kind,
                ),
            )
        for name, q in zip(("B3", "B2-end"), weak_values):
            v = q[0] if local else q
            sy[name] = add(sy["B2"], self.g[name], v)
            if local:
                lo[name] = lo["B2"]
        for name, idx in [("back16", (16,)), ("backOther", (4, 8, 32))]:
            put(name, combine(hybrid(a, t, idx), self.w["A0"], self.bias, False))
        for k in ("noOwn", "noJoint", "noBoth", "B1Pool"):
            put(k, combine(b, self.w["B1" if k == "B1Pool" else k], self.bias, True))
        for name, x, y in [("L32", b, a), ("error32", a, b)]:
            put(
                name,
                combine(
                    torch.cat([x[..., :1], y[..., 1:]], -1),
                    self.w["A0"],
                    self.bias,
                    False,
                ),
            )
        for name, v in zip(("W", "W1"), weak_values):
            sy[name] = v[0] if local else v
            if local:
                lo[name] = v[1]
        for k in ("T0", "AR-MS", "back32"):
            for j, part in enumerate(("own", "joint"), 1):
                name = k + "." + part
                err = d[k][..., j].abs()
                sy[name] = err.mean((1, 2))
                if local:
                    lo[name] = err.mean(2)
        return sy, lo, comp
