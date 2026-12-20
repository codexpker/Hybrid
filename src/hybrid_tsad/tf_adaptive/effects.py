"""All differences, interactions and controlled contrasts use paired draws."""

import numpy as np
from ..tf_five.effects import estimates
from .plan import ROWS, T, C, D, REG


def comparisons(v):
    a = "Adaptive.off"
    g = "Global.off"

    def delta(x, y):
        if x in v and y in v:
            yield x + "-" + y, v[x] - v[y]

    for left, right in [
        (
            T,
            [
                C,
                "Z0",
                D,
                a,
                "eo",
                "ej",
                "Global.11",
                "Fixed.11",
                "Original.11",
                g,
                "Fixed.off",
            ],
        ),
        (a, [g, C, "Z0", "Fixed.off", "V8", "eo", "ej", "linear"]),
        (g, [C, "Fixed.off"]),
        ("Fixed.off", [C, "linear", "V8"]),
        ("screenD", [D, "Original.10"]),
        (D, [C]),
    ]:
        for y in right:
            yield from delta(left, y)
    yield "H1_by_gate", v[T] - v[a] - (v["Global.11"] - v[g])
    for r in ROWS:
        off, x, y, z, u = [r + "." + c for c in ("off", "00", "10", "01", "11")]
        for p, q in [
            (y, x),
            (u, z),
            (z, x),
            (u, y),
            (u, off),
            (x, off),
            (y, off),
            (z, off),
        ]:
            yield from delta(p, q)
        yield r + ".interaction", (v[u] - v[y]) - (v[z] - v[x])
    for r in ("Global", "Original"):
        for name in ("Adaptive+" + r, r + "+Adaptive"):
            yield from delta(name, r + ".11")
            yield from delta(T, name)
    for col in ("off", "11"):
        for group in ["constant", "shuffle", "noW", *REG]:
            yield from delta("Adaptive." + col, group + "." + col)
    for name in ("h1frequency", "h1continuous"):
        yield from delta(T, name)


def attributes(arrays, domain, seed, metric, kind, task="real", cut="own"):
    seen = set()
    for effect, x in comparisons(arrays):
        if effect in seen:
            continue
        seen.add(effect)
        if not np.isfinite(x[0]):
            continue
        yield dict(
            domain=domain,
            seed=seed,
            metric=metric,
            task=task,
            calibration=cut,
            panel=kind,
            effect=effect,
            **estimates(x),
        )
