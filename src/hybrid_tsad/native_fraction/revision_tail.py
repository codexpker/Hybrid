"""Normal reference for receiver innovations and gradients of the fixed deployment score."""

import json
import os
from functools import lru_cache
import numpy as np
import torch
from .revision import parent, OUT
from .train import batches, normal_groups, write


def reference(x):
    ls = x[..., 4].ravel()
    t = np.log1p(np.maximum(x[..., 0], 0) / 8).ravel()
    cuts = np.quantile(ls, [0.25, 0.5, 0.75])
    bins = np.searchsorted(cuts, ls, side="right")
    overall = np.quantile(t, [0.05, 0.50, 0.95])
    floor = max(1e-6, 0.1 * (overall[2] - overall[0]))
    rows = []
    for i in range(4):
        a = t[bins == i]
        l, m, u = np.quantile(a, [0.05, 0.50, 0.95]) if len(a) >= 32 else overall
        rows.append([m, max(m - l, floor), max(u - m, floor)])
    return {"cuts": cuts.tolist(), "scales": rows}


@lru_cache(3)
def groups(domain):
    return normal_groups(domain)


def bucket(x, ref):
    return np.asarray(ref["scales"])[
        np.searchsorted(ref["cuts"], x[..., 4], side="right")
    ]


def evidence(x, theta, ref, gradient=False):
    q, h, k, _, ls = np.moveaxis(x, -1, 0)
    t = np.tanh(ls)
    b = np.tanh(theta[0] + theta[1] * t)
    u = np.tanh(theta[2] + theta[3] * t)
    gain = np.exp(2 * u)
    energy = gain * np.maximum(q - 2 * b * h + b * b * k, 0)
    value = np.log1p(energy / 8)
    med, lower, upper = np.moveaxis(bucket(x, ref), -1, 0)
    slope = np.where(value >= med, 1 / upper, -1 / lower)
    local = (value - med) * slope
    top = int(np.ceil(np.sqrt(x.shape[-2])))
    ids = np.argsort(-local, axis=-1, kind="stable")[..., :top]
    score = np.take_along_axis(local, ids, axis=-1).mean(-1)
    if not gradient:
        return score
    eb = slope / (8 + energy) * 2 * gain * (b * k - h) * (1 - b * b)
    eg = slope / (8 + energy) * energy * 2 * (1 - u * u)
    g = np.stack([eb, eb * t, eg, eg * t], -1)
    return score, np.take_along_axis(g, ids[..., None], axis=1).mean(1)


@lru_cache(12)
@torch.no_grad()
def calibrate(v, seed, domain, init):
    m, sha = parent(v, seed, domain, init)
    out = OUT / "calibration" / domain / f"{v}_{seed}_{init}.json"
    if out.exists():
        a = json.loads(out.read_text())
        assert a["parent"] == sha
        return a["ref"]
    data = groups(domain)
    combined = []
    for role, count in (("fit", 32), ("select", 8)):
        rng = np.random.default_rng(34027 if role == "fit" else 34029)
        panel = []
        for _ in range(count):
            for w in batches(data[role], rng, 32):
                st = m(w)[0].cpu().numpy()
                # Equal domain and window mass despite different source widths.
                channels = rng.integers(st.shape[1], size=(len(st), 32))
                panel.append(np.take_along_axis(st, channels[..., None], axis=1))
        x = np.concatenate(panel)
        if role == "fit":
            ref = reference(x)
        q = np.log1p(x[..., 0] / 8)
        med, lo, hi = np.moveaxis(bucket(x, ref), -1, 0)
        by = np.searchsorted(ref["cuts"], x[..., 4], side="right")
        for i in range(4):
            use = by == i
            if use.any():
                combined.append(
                    dict(
                        role=role,
                        bin=i,
                        points=int(use.sum()),
                        lower=float(((q - med) < -lo)[use].mean()),
                        upper=float(((q - med) > hi)[use].mean()),
                    )
                )
    temporary = out.with_suffix(f".{os.getpid()}.tmp")
    write(temporary, dict(parent=sha, ref=ref, coverage=combined))
    temporary.replace(out)
    return ref
