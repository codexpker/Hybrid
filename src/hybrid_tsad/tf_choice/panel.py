"""Use sealed C endpoints. Reconstruct only missing relationship context on old clocks."""

import torch
from ..tf_adaptive.panel import Panel as Previous, shared
from ..tf_adaptive.model import pool, frozen
from ..tf_multiscale.model import raw_inputs, statistics, reference
from ..tf_five.model import local_inputs
from .model import score, context, center, load, hidden, centered
from .plan import ROOT, STATES, REF, ALL, C, F, L, T, EXTRA, read


def relation(x):
    z, v, _, raw, _ = raw_inputs(x, x.isfinite())
    stats, ok, _ = statistics(z, v, False)
    legal = ok & ~torch.eye(
        x.shape[1], device=x.device, dtype=torch.bool
    ).repeat_interleave(7, 1)
    ref = reference(raw, v, stats, legal)
    # Removed slots never enter the selector. Preserve the exact original 32-slot layout.
    blank = x.new_zeros((*x.shape[:2], 4, 3))
    f, v = local_inputs(blank, ref, v)
    return pool(f, v), v


class Panel:
    def __init__(self, k, full=True):
        self.seed = k
        if full:
            self.old = Previous(k)
        self.scale = frozen(k)
        self.gates = {n: load(k, n) for n in STATES}
        self.m = center(k)
        self.avg = read(ROOT / f"jobs/{k}/{T}/done.json")["mean"]
        self.keys = ALL + EXTRA

    def combine(self, refs, c, v, swap=None):
        p = torch.stack([refs[n] for n in (F, L, C)], 1)
        live = v.any((1, 2))
        x = context(self.scale, c, v)
        qs = {n: net(x).sigmoid() for n, net in self.gates.items()}
        q = qs[T]
        qs.update(
            half=0.5,
            constant=self.avg,
            continuous=self.gates[T](hidden(x, 0, 3)).sigmoid(),
            frequency=self.gates[T](hidden(x, 6, 22)).sigmoid(),
        )
        res = {n: score(p, self.m, r, live) for n, r in qs.items()}
        res.update(refs)
        if swap is None:
            gap = centered(p, self.m)[1]
            res.update({"q." + n: qs[n] for n in STATES})
            res.update(gap=gap, impact=q * gap, live=live.float())
            self.keys = ALL + EXTRA
        else:
            aligned, pre = swap
            res["fixed_gate.Adaptive.11"] = pre[:, 4]
            p1 = torch.stack([aligned[n] for n in (F, L, C)], 1)
            for i, n in enumerate(STATES):
                res["sync." + n] = score(p1, self.m, qs[n], live)
                res["fixed_gate." + n] = score(p, self.m, pre[:, i], live)
            for n in REF + ["half", "constant", "frequency", "continuous"]:
                res["sync." + n] = (
                    aligned[n] if n in REF else score(p1, self.m, qs[n], live)
                )
                if n != "Adaptive.11":
                    res["fixed_gate." + n] = (
                        res[n]
                        if n in REF or n in ("half", "constant")
                        else score(
                            p, self.m, pre[:, 5 if n == "frequency" else 6], live
                        )
                    )
            self.keys = (
                ALL + ["sync." + n for n in ALL] + ["fixed_gate." + n for n in ALL]
            )
        return torch.stack([res[n] for n in self.keys], 1)

    def cached(self, x, values):
        c, v = relation(x)
        return self.combine(dict(zip(REF, values.unbind(1))), c, v)

    def __call__(self, x, alt=None, pre=None):
        o = self.old
        a, f, v, c, z0, changed = shared(o.c, o.z0, x, alt)
        res, diag, w = o.parts(a, f, v, c, z0)
        refs = {n: res[n] for n in REF}
        if alt is None:
            out = self.combine(refs, c, v)
            # Additional input to the frozen-q intervention only.
            ctx = context(self.scale, c, v)
            prior = torch.cat(
                (
                    out[:, len(ALL) : len(ALL) + len(STATES)],
                    w,
                    self.gates[T](hidden(ctx, 6, 22)).sigmoid()[:, None],
                    self.gates[T](hidden(ctx, 0, 3)).sigmoid()[:, None],
                ),
                1,
            )
            return out, prior
        a1 = a.clone()
        a1[:, 4] = o.c.gamma * changed
        a1[:, 0] = a[:, 7] + a1[:, 4]
        fixed = o.scale.fixed(a1)
        sync = {
            C: a1[:, 0],
            F: fixed,
            L: a1[:, 0] + diag["delta." + L],
            "Original.00": a1[:, 0] + diag["delta.Original.00"],
            "Fixed.11": fixed + diag["delta.Fixed.11"],
            "Adaptive.11": o.scale.mix(a1, w) + diag["delta.Adaptive.11"],
            "Z0": z0 + (a1[:, 4] - a[:, 4]),
            "eo": res["eo"],
            "ej": res["ej"],
        }
        frozen = o.scale.mix(a, pre[:, 4:8]) + diag["delta.Adaptive.11"]
        return self.combine(
            refs, c, v, (sync, torch.cat((pre[:, :4], frozen[:, None], pre[:, 8:]), 1))
        )
