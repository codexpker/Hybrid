"""Paired intervals on the original complete axis, common draws across methods and seeds."""

import numpy as np
from ..conditional_validity import common as cv


def weighted_ap(pos, neg, ev, ng, w):
    """Exact precision at each positive score. Merge ties, without replicating windows."""
    ip = np.argsort(-pos, kind="stable")
    ix = np.argsort(-neg, kind="stable")
    left = np.searchsorted(-pos[ip], -pos[ip], side="right") - 1
    right = np.searchsorted(-neg[ix], -pos[ip], side="right")
    lab = ev[ip]
    back = ng[ix]
    chunks = []
    bs = min(100, max(3, 1_200_000 // len(neg)))
    for start in range(0, len(w), bs):
        v = w[start : start + bs]
        cp = v[:, lab]
        tp = cp.cumsum(axis=1)[:, left]
        fp = np.zeros((len(v), len(ix) + 1), dtype=np.float64)
        np.cumsum(v[:, back], axis=1, out=fp[:, 1:])
        prec = tp / (tp + fp[:, right])
        chunks.append((cp * prec).sum(1) / cp.sum(1))
    return np.concatenate(chunks)


def full_draws(y, start, task, panel, values):
    """Each event and negative 1,536-sample block keeps one shared multiplier."""
    e = np.flatnonzero(y)
    n = np.flatnonzero(~y)
    event = np.cumsum(np.r_[0, np.diff(e) > 1])
    blocks = np.unique((n + start) // cv.BLOCK, return_inverse=True)[1]
    k, b = int(event[-1] + 1), int(blocks.max() + 1)
    sparse = min(k, b) < 2
    rng = cv.generator(("complete", task, panel))
    weights = np.ones((1 if sparse else cv.NREP + 1, k + b))
    if not sparse:
        weights[1:] = rng.exponential(size=(cv.NREP, k + b))
    curves = []
    for col in values:
        if sparse:
            a = weighted_ap(col[e], col[n], event, blocks + k, weights)
            curves.append(np.full(cv.NREP + 1, a[0]))
        else:
            curves.append(weighted_ap(col[e], col[n], event, blocks + k, weights))
    return np.stack(curves, 1), k, b, sparse
