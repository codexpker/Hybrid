"""One shared frozen forward per input and seed. Only evidence and corrections vary."""

import torch
from ..tf_multiscale.model import raw_inputs, statistics, reference
from ..tf_pool.scores import combine, weak, add
from ..tf_five.model import new_head, local_inputs
from .model import parent, load, Gate, frozen, correction, hide, pool
from .plan import ROOT, read, ROWS, STATES, ALL, D, T, REG, ORDER, cfg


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
        pool(f, valid),
        add(zx, z0.gamma, w),
        changed,
    )


class Panel:
    def __init__(self, k):
        self.c = parent(k)
        self.z0 = parent(k, "Z0")
        self.gates = {r: load(k, r, Gate(k, r)) for r in ROWS[2:]}
        self.scale = frozen(k)
        self.mean = torch.tensor(
            read(ROOT / f"jobs/{k}/Adaptive/done.json")["mean"], device="cuda"
        )
        self.head = {
            m: parent(k, "D").head if m == D else load(k, m, new_head(k))
            for m in STATES
            if not m.endswith(".off")
        }
        self.keys = []

    def parts(self, a, f, v, c, z0):
        s = self.scale
        ok = v.any((1, 2))
        h, p, o, j, V, eo, ej, X, W, W1 = a.unbind(1)
        ctx = s.context(c, v)
        weights = {r: g(ctx, ok) for r, g in self.gates.items()}
        bases = {
            "Original": h,
            "Fixed": torch.where(ok, s.fixed(a), h),
            **{r: s.mix(a, q) for r, q in weights.items()},
        }
        w = weights["Adaptive"]
        results = {}
        diag = {}
        for r, h0 in bases.items():
            results[r + ".off"] = h0
            for flag in ("00", "10", "01", "11"):
                key = r + "." + flag
                d, raw = correction(self.head[key], flag, f, v, s)
                results[key] = h0 + d
                diag["delta." + key] = d
                diag["raw." + key] = raw
        results.update(
            Z0=z0,
            eo=eo,
            ej=ej,
            p=p,
            O=o,
            J=j,
            R=o + j,
            X=X,
            V=V,
            RV=o + j + V,
            W=W,
            W1=W1,
            V8=s.v8(a),
            linear=0.5 * (X + s.direct(a)) + V,
            screenD=h + self.head[D](hide(f, 1, 6), v),
        )
        for i, name in enumerate(ORDER):
            diag["a." + name] = w[:, i]
            diag["part." + name] = (w[:, i] - 1) * (a[:, 1 + i] - s.m[i])
        diag.update(
            coverage=v.float().mean((1, 2)),
            relation=f[..., 11].mean((1, 2)),
            available=f[..., 9].mean((1, 2)),
        )
        for r in ("Global", "Original"):
            results["Adaptive+" + r] = bases["Adaptive"] + diag["delta." + r + ".11"]
            results[r + "+Adaptive"] = bases[r] + diag["delta." + T]
        for key in REG:
            z = ctx.view(-1, 4, 2, 28).clone()
            if key.startswith("s"):
                z[:, (4, 8, 16, 32).index(int(key[1:]))] = 0
            else:
                lo, hi = cfg()["slices"][key]
                z[..., lo:hi] = 0
            results[key + ".off"] = s.mix(a, self.gates["Adaptive"](z.flatten(1), ok))
        results["constant.off"] = s.mix(
            a, self.mean.expand_as(w).masked_fill(~ok[:, None], 1)
        )
        for key in REG + ["constant"]:
            results[key + ".11"] = results[key + ".off"] + diag["delta." + T]
        for flag in ("off", "11"):
            results["noW." + flag] = results["Adaptive." + flag] - w[:, 3] * V
        for group in ("continuous", "frequency"):
            results["h1" + group] = (
                bases["Adaptive"]
                + correction(
                    self.head[T], "11", hide(f, *cfg()["slices"][group]), v, s
                )[0]
            )
        return results, diag, w

    def __call__(self, b, alt=None, fixed=None):
        a, f, v, c, z0, changed = shared(self.c, self.z0, b, alt)
        res, diag, w = self.parts(a, f, v, c, z0)
        if alt is None:
            out = {**{n: res[n] for n in ALL}, **diag}
        else:
            out = {n: res[n] for n in STATES + ["Z0"]}
            # Prediction & original W retained for the main swap. Sync replaces W too.
            h = a[:, 7] + self.c.gamma * changed
            dw = self.c.gamma * changed - a[:, 4]
            a1 = a.clone()
            a1[:, 0] = h
            a1[:, 4] = self.c.gamma * changed
            for n in STATES:
                row, flag = n.split(".")
                score = {
                    "Original": h,
                    "Fixed": self.scale.fixed(a1),
                    "Global": self.scale.mix(
                        a1, self.gates["Global"](c, v.any((1, 2)))
                    ),
                    "Adaptive": self.scale.mix(a1, w),
                }[row]
                out["sync." + n] = (
                    score if flag == "off" else score + diag["delta." + n]
                )
                froze = (
                    self.scale.mix(a, fixed) if row == "Adaptive" else res[row + ".off"]
                )
                out["fixed_gate." + n] = (
                    froze if flag == "off" else froze + diag["delta." + n]
                )
            out["sync.Z0"] = z0 + dw
            out["fixed_gate.Z0"] = z0
            for n in ("eo", "ej", "W"):
                out[n] = res[n]
        self.keys = list(out)
        return torch.stack(list(out.values()), 1)
