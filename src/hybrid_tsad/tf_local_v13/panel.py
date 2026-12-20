"""Shared original V11 forward. Cache reuse never broadcasts the pooled prototype."""

import numpy as np
import torch

from ..tf_adaptive import model as old
from ..tf_choice import model as past
from ..tf_five.model import local_inputs, new_head
from ..tf_multiscale.model import raw_inputs, reference, statistics
from ..tf_pool.scores import add, combine, weak
from .model import extract, fixed, load, reduce
from .plan import ALL, EXTRA, REF, STATES, C, F, L, T, V, cfg, v12


def shared(c, z0, b, alt=None):
    # Same order and reductions as tf_pool.model.Model.forward and tf_five.Panel.
    tf = c.m.tf
    x, v, s, raw, m = raw_inputs(b, b.isfinite())
    hist = (tf.context(x, v, 32)[1], *statistics(x, v, False))
    A, sup, diff, stats, legal = tf.graph(x, v, return_pairs=True, prepared=hist)
    ref = reference(raw, v, stats, legal)
    direct = ref if alt is None else reference(raw, v, stats, legal, alt)
    w, w1 = weak(ref)
    changed = weak(direct)[0] if alt is not None else w
    replacement = {n: c.m.own(raw, v, n) for n in (4, 8, 16)}
    prepared = {n: tf.prepare(x, v, n) for n in (4, 8, 16, 32)}

    def part(n, g, r):
        detail = []
        e, mu, _ = tf.scale(
            x,
            v,
            *g,
            n,
            raw,
            m,
            s,
            direct,
            prepared=prepared[n],
            reader=r,
            replacement=replacement.get(n),
            details=detail,
        )
        err = torch.stack(
            [s[..., 0] * (x[..., -1] - a[..., -1]) for a in (detail[0][0], mu)], -1
        )
        return e, err.masked_fill(~v[..., -1, None], 0)

    long = part(32, (A, sup, diff), None)

    def short(reader):
        g = tf.graph(x, v, reader=reader, prepared=hist)
        rows = [part(n, g, reader) for n in (4, 8, 16)] + [long]
        return torch.cat(
            [
                tf.classify(torch.stack([p[0] for p in rows], 2))[0][..., None],
                torch.stack([p[1] for p in rows], 2),
            ],
            -1,
        )

    z = short(c.reader)
    X, _, (p, eo, ej, O, J) = combine(z, c.w, tf.bias, True)
    zx = combine(short(z0.reader), z0.w, tf.bias, True)[0]
    h = add(X, c.gamma, w)
    f, valid = local_inputs(z, direct, v)
    return (
        torch.stack((h, p, O, J, c.gamma * w, eo, ej, X, w, w1), 1),
        f,
        valid,
        old.pool(f, valid),
        add(zx, z0.gamma, w),
        changed,
        c.w[0] * z[..., 0],
    )


def mass(p, v):
    z = p.masked_fill(~v, -torch.inf).masked_fill(~v.any((1, 2), keepdim=True), 0)
    return z.flatten(1).softmax(1).reshape_as(z).masked_fill(~v, 0)


def cycle(d, ok, priority):
    # Put eligible channels in a seeded cyclic order independently for each scale.
    order = priority.expand_as(d).masked_fill(~ok, d.size(1)).argsort(1)
    count = ok.sum(1, keepdim=True)
    pos = torch.arange(d.size(1), device=d.device)[None, :, None]
    target = torch.where(pos < count, (pos + 1) % count.clamp_min(1), pos)
    ranked = d.gather(1, order)
    return torch.zeros_like(d).scatter(1, order, ranked.gather(1, target))


ALIGNED = [n for n in STATES if n.startswith("Aligned")]
LOCAL = ["m" + str(i) for i in [4, 8, 16, 32]] + ["proto"]
for n in ALIGNED:
    LOCAL.extend([n + "." + x for x in ["m4", "m8", "m16", "m32", "local", "lift"]])


class Panel:
    def __init__(self, k):
        self.seed = k
        self.net = old.parent(k)
        self.z0 = old.parent(k, "Z0")
        self.scale = old.frozen(k)
        self.heads = {n: load(k, n) for n in STATES}
        self.original = {n: old.load(k, n, new_head(k)) for n in [L, "Fixed.11"]}
        self.m = past.center(k)
        self.gates = {n: past.load(k, n) for n in [V, v12.GP]}
        self.prio = {}

    def refs(self, a, f, v, c, z0):
        h = a[:, 0]
        r = fixed(a, v, self.scale)
        l = h + old.correction(self.original[L], "11", f, v, self.scale)[0]
        out = {
            C: h,
            F: r,
            L: l,
            "Fixed.11": r
            + old.correction(self.original["Fixed.11"], "11", f, v, self.scale)[0],
            "Z0": z0,
            "eo": a[:, 5],
            "ej": a[:, 6],
        }
        x = past.context(self.scale, c, v)
        for name, q in {
            "half": 0.5,
            **{n: g(x).sigmoid() for n, g in self.gates.items()},
        }.items():
            out[name] = past.score(torch.stack((r, l, h), 1), self.m, q, v.any((1, 2)))
        return out

    def corrections(self, p, f, v):
        ok = v & (f[..., 11] > 0)
        b = self.scale.b
        d = {n: g(f, v, b) for n, g in self.heads.items()}
        x = d[T]
        c = x.shape[1]
        if c not in self.prio:
            a = np.stack(
                [
                    np.random.default_rng(
                        np.random.SeedSequence([cfg()["shuffle"], c, i])
                    ).permutation(c)
                    for i in range(4)
                ],
                1,
            )
            self.prio[c] = torch.tensor(a, device=p.device)[None]
        u = cycle(x, ok, self.prio[c])
        corr = {n: reduce(p, t, v, n.startswith("Aligned")) for n, t in d.items()}
        corr["permute"] = reduce(p, u, v)
        for i, n in enumerate(["s4", "s8", "s16", "s32"]):
            t = x.clone()
            t[..., i] = 0
            corr[n] = reduce(p, t, v)
        for n, (a, z) in cfg()["ablate"].items():
            corr[n] = reduce(p, self.heads[T](old.hide(f, a, z), v, b), v)
        base = mass(p, v)
        extra = dict(
            skip=(ok.sum(1) < 2).float().mean(1),
            support=ok.float().mean((1, 2)),
            max_mass=base.amax((1, 2)),
            max_after=mass(p + x, v).amax((1, 2)),
            delta_sd=x.std((1, 2), unbiased=False),
        )
        return corr, extra, d, base

    def combine(self, r, corr, extra):
        out = {
            **r,
            **{n: r[F] + z for n, z in corr.items()},
            "off": r[F],
            "transplant": r[F] + (r[L] - r[C]),
            **extra,
        }
        return torch.stack([out[n] for n in ALL + EXTRA], 1)

    def cached(self, x, values, local=False):
        _, f, v, p = extract(self.net, x)
        corr, extra, d, base = self.corrections(p, f, v)
        self.keys = ALL + EXTRA
        out = self.combine(dict(zip(REF, values.unbind(1))), corr, extra)
        return (out, self.detail(p, v, d, base)) if local else out

    def detail(self, p, v, d, base):
        def local(z):
            return (
                z.masked_fill(~v, -torch.inf)
                .logsumexp(-1)
                .masked_fill(~v.any(-1), 0)[..., None]
            )

        cols = [base, local(p)]
        for n in ALIGNED:
            a = mass(p + d[n], v)
            # Receiver ablation: sum the original softmax(p+d) weighted by exp(-d) there.
            lift = -torch.log1p(
                (a.double() * (-d[n].double()).expm1()).sum(-1, keepdim=True)
            ).float()
            cols.extend([a, local(p + d[n]), lift])
        return torch.cat(cols, -1)

    def __call__(self, x, alt=None, pre=None):
        a, f, v, c, z0, changed, p = shared(self.net, self.z0, x, alt)
        corr, extra, d, base = self.corrections(p, f, v)
        y = self.combine(self.refs(a, f, v, c, z0), corr, extra)
        if alt is None:
            self.keys = ALL + EXTRA
            return y, self.detail(p, v, d, base)
        a1 = a.clone()
        a1[:, 4] = self.net.gamma * changed
        a1[:, 0] = a[:, 7] + a1[:, 4]
        sync = self.combine(
            self.refs(a1, f, v, c, z0 + (a1[:, 4] - a[:, 4])), corr, extra
        )
        self.keys = ALL + ["sync." + n for n in ALL]
        return torch.cat([y[:, : len(ALL)], sync[:, : len(ALL)]], 1)
