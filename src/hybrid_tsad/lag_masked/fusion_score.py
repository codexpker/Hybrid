"""One rule for archives, controlled backgrounds and standalone inference."""

import numpy as np


def norm(x, base):
    m = max(float(np.median(base)), 1e-8)
    data = np.log1p(base / m)
    scale = max(np.quantile(data, 0.95) - np.median(data), 0.01)
    return (np.log1p(x / m) - np.log(2)) / scale, scale


def tail(s, x):
    return (1 + len(s) - np.searchsorted(np.sort(s), x, side="left")) / (1 + len(s))


def evidence(x, r, a, b):
    direct, spread = norm(x, a)
    p = tail(a, x)
    q = np.quantile(b, [1 / 3, 2 / 3])
    group = np.searchsorted(q, r)
    ref = np.searchsorted(q, b)
    g = np.zeros_like(r, dtype=float)
    for j in range(3):
        k = group == j
        vals = a[ref == j]
        if not k.any() or not len(vals):
            continue
        fraction = len(vals) / (64 + len(vals))
        p[k] = fraction * tail(vals, x[k]) + (1 - fraction) * p[k]
        g[k] = r[k] * fraction * min(1.0, spread / norm(vals, vals)[1])
    return direct.clip(min=0), (np.log(0.5 / p) / np.log(10)).clip(min=0), g


def combine(ref, data, tags=("B1", "OLS", "B2"), extras=True):
    # Fit scale, reliability and empirical tails exclusively in the first block.
    n = int(ref["n"])
    c = norm(np.asarray(data["C"], float), np.asarray(ref["C"][:n], float))[0]
    result = {"C": data["C"]}
    gates = {}
    if extras:
        for name in ("abs", "C26", "C27", "C_a2"):
            if name in data:
                result[name] = data[name]
        if "C26" in data:
            z = norm(np.asarray(data["C26"], float), np.asarray(ref["C26"][:n], float))[
                0
            ]
            result["ensemble"] = c + 0.5 * z.clip(min=0)
    for tag in tags:
        name = tag + "_a2"
        direct, t, g = evidence(
            np.asarray(data[name], float),
            data["R"],
            np.asarray(ref[name][:n], float),
            ref["R"][:n],
        )
        gates[tag] = g
        if tag in data:
            result[tag] = data[tag]
        result[name] = data[name]
        result[tag + "_tail"] = t
        for suffix, val in [("raw", direct), ("tail", t)]:
            result[tag + "_H2_" + suffix] = c + 0.5 * val
            result[tag + "_H3_" + suffix] = c + 0.5 * val * g
    return result, gates


def calibrated(ref, data, tags=("B1", "OLS", "B2"), extras=True):
    n = int(ref["n"])
    cal = {k: x[n:] for k, x in ref.items() if k in data}
    assert min(len(a) for a in cal.values()) >= 20
    train, _ = combine(ref, cal, tags, extras)
    s, g = combine(ref, data, tags, extras)
    assert set(s) == set(train)
    cut = {
        k: np.sort(v)[int(np.ceil(0.95 * (1 + len(v)))) - 1] for k, v in train.items()
    }
    assert all(np.isfinite(v).all() for v in [*s.values(), *g.values(), *cut.values()])
    return s, cut, g
