"""Paired differences before interval estimation. Predefined primary family."""

import numpy as np

from ..tf_five.effects import estimates
from .plan import AD, ALL, FD, FK, C, F, L, T, V, cfg


def comparisons(v):
    for a, bases in [
        (T, [z for z in ALL if z != T]),
        (AD, [FD, F]),
        (FK, [FD, F]),
        (FD, [F]),
        (F, [C, "Z0", V, L]),
        (L, [C, "Z0"]),
    ]:
        for b in bases:
            if a in v and b in v:
                yield a + "-" + b, v[a] - v[b]
    yield "interaction", (v[T] - v[FK]) - (v[AD] - v[FD])
    yield "aligned_mean", 0.5 * ((v[T] - v[FK]) + (v[AD] - v[FD]))
    yield "keep_mean", 0.5 * ((v[T] - v[AD]) + (v[FK] - v[FD]))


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
                primary=name
                in [
                    T + "-" + b
                    for b in cfg()["primary"] + ([L] if kind == "control" else [])
                ],
                **estimates(x),
            )
