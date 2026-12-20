"""Paired differences before interval estimation. Predefined primary family."""

import numpy as np
from ..tf_five.effects import estimates
from .plan import C, D, F, L, GD, GP, CD, T, cfg


def comparisons(v):
    for a, bases in [
        (
            T,
            [
                GP,
                CD,
                "half",
                C,
                "Z0",
                F,
                L,
                GD,
                D,
                "Fixed.11",
                "Adaptive.11",
                "eo",
                "ej",
                "constant",
                "shuffle",
                "continuous",
                "frequency",
            ],
        ),
        (GP, [GD, "half", C]),
        (CD, [GD, "half", C]),
        (GD, ["half", C]),
        ("half", [C, F, L]),
        (F, [C, "Z0", L]),
        (L, [C, "Z0"]),
    ]:
        for b in bases:
            if a in v and b in v:
                yield a + "-" + b, v[a] - v[b]
    yield "interaction", (v[T] - v[GP]) - (v[CD] - v[GD])
    yield "context_mean", 0.5 * ((v[T] - v[GP]) + (v[CD] - v[GD]))
    yield "pair_mean", 0.5 * ((v[T] - v[CD]) + (v[GP] - v[GD]))


def attributes(arrays, domain, seed, metric, kind, task="real", cut="own"):
    for name, x in comparisons(arrays):
        if np.isfinite(x[0]):
            yield dict(
                domain=domain,
                seed=seed,
                metric=metric,
                task=task,
                calibration=cut,
                panel=kind,
                effect=name,
                primary=name in [T + "-" + b for b in cfg()["primary"]],
                **estimates(x),
            )
