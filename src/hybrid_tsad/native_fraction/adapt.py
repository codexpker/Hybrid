"""Cached exact Gaussian/Student losses. Only four scalar coefficients change."""

import numpy as np
from scipy.special import expit


def terms(x, theta, mode):
    q, h, k, ld, ls = np.moveaxis(x, -1, 0)
    t = np.tanh(ls)
    b = np.tanh(theta[0] + theta[1] * t)
    u = np.tanh(theta[2] + theta[3] * t)
    g = 2 * u
    gain = np.exp(g)
    energy = gain * np.maximum(q - 2 * b * h + b * b * k, 0)
    db = 2 * gain * (b * k - h)
    if mode == "KL":
        loss = (8 * (gain - 1 - g) + gain * b * b * k) / 16
        eb = 2 * gain * b * k / 16
        eg = (8 * (gain - 1) + gain * b * b * k) / 16
    elif mode == "U":
        loss = (12 * np.log1p(energy / 4) - ld - 8 * g) / 16 + ls
        weight = 12 / (4 + energy)
        eb = weight * db / 16
        eg = (weight * energy - 8) / 16
    else:
        loss = (energy - ld - 8 * g) / 16 + ls
        eb = db / 16
        eg = (energy - 8) / 16
    if mode == "score":
        return loss.max(-1)
    eb *= 1 - b * b
    eg *= 2 * (1 - u * u)
    grad = np.stack((eb, eb * t, eg, eg * t), -1)
    if mode == "rank":
        idx = np.argmax(loss, -1)
        return loss[np.arange(len(idx)), idx], grad[np.arange(len(idx)), idx]
    return loss.mean(), grad.reshape(-1, 4).mean(0)


def update(feats, plans, ref, mode, rank_fn=None):
    theta = np.zeros(4)
    first = np.zeros(4)
    second = np.zeros(4)
    indices = plans["u" if mode == "U" else "copy"]
    rng = np.random.default_rng(90127)
    curve = []
    for i, idx in enumerate(indices):
        loss, grad = terms(feats[idx], theta, mode)
        for bank in ref:
            ids = rng.integers(len(bank), size=8)
            v, d = terms(bank[ids], theta, "KL")
            loss += v / len(ref)
            grad += d / len(ref)
        if mode == "F":
            scorer = (
                rank_fn if rank_fn is not None else lambda x, t: terms(x, t, "rank")
            )
            a, ga = scorer(feats[plans["positive"][i]], theta)
            b, gb = scorer(feats[plans["negative"][i]], theta)
            w = plans["weights"] / plans["weights"].sum()
            margin = 1 + b - a
            loss += w @ np.logaddexp(0, margin)
            grad += (w * expit(margin)) @ (gb - ga)
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        step = i + 1
        lr = 0.003 * min(1, step / (len(indices) // 10))
        theta -= (
            lr * first / (1 - 0.9**step) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
        )
        if step == 1 or step % 240 == 0 or step == len(indices):
            curve.append([step, float(loss), theta.tolist()])
    assert np.isfinite(theta).all()
    return theta, curve
