"""Sufficient statistics for updating a history-conditioned prediction in observation space."""

from functools import lru_cache
import numpy as np
import torch
from .reference_model import parent, affine
from .revision_tail import groups, reference
from .train import batches


@torch.no_grad()
def features(net, x, rich=False):
    h, y = x.transpose(1, 2).split([64, 8], -1)
    mu, s, p, _ = net.distribution(h)
    r = (y - mu) / s
    q = (r[..., None, :] @ p @ r[..., None]).squeeze(-1)
    ld = torch.linalg.slogdet(p).logabsdet
    ls = s[..., 0].log()
    stats = torch.cat(
        (q, torch.zeros_like(q).expand(-1, -1, 2), ld[..., None], ls[..., None]), -1
    )
    if rich:
        pred, g, _, _, *_ = affine(h)
        sender = g * ((pred - pred.mean(-1, True)) / s).tanh()
        own = ((h[..., -8:] - h[..., -8:].mean(-1, True)) / s).tanh()
        d = torch.stack((sender - sender.mean(-1, True), own - own.mean(-1, True)), -1)
        pd = p @ d
        cross = (r[..., None, :] @ pd).squeeze(-2)
        gram = d.mT @ pd
        context = torch.cat(
            (
                torch.ones_like(s),
                h.mean(-1, True).tanh(),
                ls[..., None].tanh(),
                ((h[..., -1:] - h.mean(-1, True)) / s).tanh(),
                g,
                own.abs().mean(-1, True),
            ),
            -1,
        )
        stats = torch.cat((stats, cross, gram.flatten(-2), context), -1)
    return stats.cpu().numpy()


def local(x, ref):
    return np.log1p(np.maximum(x[..., 0], 0) / 8) / np.maximum(
        np.asarray(ref["scales"])[:, [0, 2]].sum(1)[
            np.searchsorted(ref["cuts"], x[..., 4], side="right")
        ],
        1e-6,
    )


def pool(v):
    k = int(np.ceil(np.sqrt(v.shape[-1])))
    return np.partition(v, -k, axis=-1)[..., -k:].mean(-1)


@lru_cache(24)
def calibrated(v, seed, dom, init):
    net, _ = parent(v, seed, dom, init)
    panels = []
    rng = np.random.default_rng(34027)
    for _ in range(32):
        for x in batches(groups(dom)["fit"], rng, 32):
            f = features(net, x)
            ids = rng.integers(f.shape[1], size=(len(f), 32))
            panels.append(np.take_along_axis(f, ids[..., None], axis=1))
    f = np.concatenate(panels)
    ref = reference(f)
    # Fit the system threshold on windows with actual widths, never resampled columns.
    rng = np.random.default_rng(50831)
    system = []
    for _ in range(8):
        for x in batches(groups(dom)["fit"], rng, 32):
            system.extend(pool(local(features(net, x), ref)))
    ref["system95"] = float(np.quantile(system, 0.95))
    return ref


def energy(x, w):
    phi = x[..., 11:]
    gain = np.tanh(phi @ w)
    g = x[..., 7:11].reshape(*x.shape[:-1], 2, 2)
    h = x[..., 5:7]
    deriv = (g @ gain[..., None])[..., 0] - h
    q = np.maximum(0, x[..., 0] + ((deriv - h) * gain).sum(-1))
    dq = 2 * deriv * (1 - gain * gain)
    return q, dq, phi


def score(x, w, ref, grad=False):
    q, dq, phi = energy(x, w)
    scale = np.maximum(
        np.asarray(ref["scales"])[:, [0, 2]].sum(1)[
            np.searchsorted(ref["cuts"], x[..., 4], side="right")
        ],
        1e-6,
    )
    val = np.log1p(q / 8) / scale
    if not grad:
        return pool(val)
    k = int(np.ceil(np.sqrt(val.shape[-1])))
    ix = np.argsort(-val, axis=1, kind="stable")[:, :k]
    rows = np.arange(len(ix))[:, None]
    d = dq[rows, ix] / ((8 + q[rows, ix]) * scale[rows, ix])[..., None]
    return val[rows, ix].mean(1), np.einsum("bki,bkj->bij", phi[rows, ix], d) / k


def fit_gradient(x, w, robust):
    q, dq, phi = energy(x, w)
    weight = 12 / (4 + q) if robust else np.ones_like(q)
    return np.einsum("bci,bcj->ij", phi, dq * weight[..., None]) / (16 * q.size)


def adapt(x, plan, banks, mode, ref):
    from scipy.special import expit

    w = np.zeros((6, 2))
    first = np.zeros_like(w)
    second = np.zeros_like(w)
    rng = np.random.default_rng(90127)
    u = mode in ("U", "ordinary", "replay")
    steps = plan["u" if u else "copy"]
    for i, ids in enumerate(steps):
        grad = fit_gradient(x[ids], w, mode == "U")
        if mode != "ordinary":
            for bank in banks:
                src = bank[rng.integers(len(bank), size=8)]
                grad += fit_gradient(src, w, False) / len(banks)
        if mode == "F":
            pos, dp = score(x[plan["positive"][i]], w, ref, True)
            neg, dn = score(x[plan["negative"][i]], w, ref, True)
            weight = plan["weights"] / plan["weights"].sum()
            grad += np.einsum("b,bij->ij", weight * expit(1 + neg - pos), dn - dp)
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        j = i + 1
        w -= (
            0.003
            * min(1, j / (len(steps) // 10))
            * first
            / (1 - 0.9**j)
            / (np.sqrt(second / (1 - 0.999**j)) + 1e-8)
        )
    assert np.isfinite(w).all()
    return w
