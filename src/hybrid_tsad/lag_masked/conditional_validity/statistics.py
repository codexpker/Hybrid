"""Descriptive paired contrasts. Resample backgrounds, or events crossed with normal blocks."""

import numpy as np

from .common import NREP, generator


def auc(positive, negative, wp=None, wn=None):
    """Probability of outranking a draw from the *whole* negative margin, ties split."""
    p, n = np.asarray(positive).ravel(), np.asarray(negative).ravel()
    if not (np.isfinite(p).all() and np.isfinite(n).all() and len(p) and len(n)):
        raise ValueError("ROC requires finite nonempty margins")
    order = np.argsort(n, kind="stable")
    left = np.searchsorted(n, p, side="left", sorter=order)
    right = np.searchsorted(n, p, side="right", sorter=order)
    if wn is not None:
        masses = np.r_[0.0, np.cumsum(np.asarray(wn)[order], dtype=float)]
        rank = (masses[left] + masses[right]) / (2 * masses[-1])
    else:
        rank = (left + right) / (2 * len(n))
    return float(np.average(rank, weights=wp))


def intervals(draws):
    return np.nanquantile(draws, [0.025, 0.975], axis=0)


def exp_draw(data, groups, tag, event=None):
    """Return joint draws for all outcomes. Empty/single-cluster plans are flagged externally."""
    data = np.asarray(data, dtype=float)
    if event is not None:
        _, ev, n = np.unique(event, return_inverse=True, return_counts=True)
        _, block = np.unique(groups, return_inverse=True)
        pairs, code = np.unique(np.stack((ev, block), 1), axis=0, return_inverse=True)
        unit = 1.0 / n[ev]
        tiny = len(n) < 2 or block.max() == 0
    else:
        _, code = np.unique(groups, return_inverse=True)
        unit = np.ones(len(data))
        tiny = code.max() == 0
    totals = np.zeros((code.max() + 1, data.shape[1] + 1))
    np.add.at(totals, code, np.column_stack([unit, data * unit[:, None]]))
    # A sole block/event has no replicated dimension. Keep it fixed in device macro intervals.
    val = totals.sum(0)
    if tiny:
        return np.broadcast_to(val[1:] / val[0], (NREP, data.shape[1])), True
    parts = []
    for x in exp_groups(tag, len(totals), pairs if event is not None else None):
        vals = x @ totals
        parts.append(vals[:, 1:] / vals[:, :1])
    return np.concatenate(parts), False


def exp_groups(tag, count, pairs=None):
    rng = generator(tag)
    for a in range(0, NREP, 128):
        b = min(128, NREP - a)
        if pairs is None:
            yield rng.exponential(size=(b, count))
        else:
            e = rng.exponential(size=(b, pairs[:, 0].max() + 1))[:, pairs[:, 0]]
            e *= rng.exponential(size=(b, pairs[:, 1].max() + 1))[:, pairs[:, 1]]
            yield e


def counts(tag, m):
    rng = generator(tag)
    for i in range(0, NREP, 100):
        yield rng.multinomial(m, np.full(m, 1.0 / m), size=min(100, NREP - i))


def cluster_samples(data, tag):
    """Bin counts avoid expanding paired backgrounds into independent copies per mask."""
    m = len(data)
    return np.vstack([draw @ data / m for draw in counts(tag, m)])


def concentration(x):
    x = np.asarray(x, dtype=float)
    mass = x[x > 0]
    return dict(
        n=len(x),
        median=float(np.median(x)),
        wins=int((x > 0).sum()),
        ties=int((x == 0).sum()),
        losses=int((x < 0).sum()),
        top3_share=np.sort(mass)[-3:].sum() / mass.sum() if len(mass) else None,
    )
