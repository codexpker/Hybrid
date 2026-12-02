"""Controlled records and generating-equation checks. No oracle fields enter the detector."""

import numpy as np

T = 612
PHI = 0.78


def energy(x):
    return float(np.square(x).sum())


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def simulate(width, lag, seed):
    if width not in (25, 31) or lag not in (1, 4, 8):
        raise ValueError("Outside the frozen controlled-record bank")
    rng = np.random.default_rng(seed)
    n = width // 2
    z = rng.normal(size=(T + 64, n + 1))
    eps = z.copy() * np.sqrt(1 - PHI**2)
    for i in range(1, len(z)):
        z[i] = PHI * z[i - 1] + eps[i]
    clean = np.column_stack(
        [z[64:, :n], z[64 - lag : -lag, :n] + 0.04 * rng.normal(size=(T, n)), z[64:, -1]]
    )
    j = seed % n
    r = j + n
    pulse = np.zeros(T)
    pulse[-32:-16] = np.sin(np.pi * np.arange(16) / 15) ** 2
    sign = (-1.0) ** (seed % 2)
    p = sign * pulse

    # Non-wrapping shifts confined to the current window.
    def delay(v, k):
        return np.r_[np.zeros(k), v[:-k]]

    keep = clean.copy()
    late = clean.copy()
    keep[:, j] += p
    late[:, j] += p
    keep[:, r] += delay(p, lag)
    late[:, r] += delay(p, lag + 4)
    weak = clean.copy()
    weak[:, r] += 0.1 * delay(p, lag)
    weak_keep = clean + (0.1 / np.sqrt(2)) * (keep - clean)
    # An independent AR channel changes its recurrence, using the same realized innovations.
    own = clean.copy()
    for i in range(T - 32, T):
        own[i, -1] = (
            PHI * ((1 - pulse[i]) * own[i - 1, -1] + pulse[i] * own[i - 4, -1]) + eps[64 + i, -1]
        )
    ctrl = clean.copy()
    response = np.zeros(T)
    for i in range(T - 32, T):
        response[i] = PHI * response[i - 1] + p[i]
    amplitude = np.sqrt(energy(own - clean) / energy(response))
    ctrl[:, -1] += amplitude * response
    variants = dict(
        clean=clean,
        propagated=keep,
        extra_delay=late,
        weak=weak,
        weak_propagated=weak_keep,
        self_lag=own,
        self_input=ctrl,
    )

    def innovation(x):
        return x[lag:, r] - x[:-lag, j]

    summaries = {}
    for name, x in variants.items():
        np.testing.assert_array_equal(x[:-32], clean[:-32])
        e = innovation(x) - innovation(clean)
        summaries[name] = dict(
            energy=energy(x - clean),
            oracle_cross_change_rms=rms(e[-32:]),
            oracle_cross_residual_rms=rms(innovation(x)[-32:]),
            oracle_self_change_rms=rms((x[1:, -1] - PHI * x[:-1, -1] - eps[65:, -1])[-32:]),
        )
    for a, b in (
        ("propagated", "extra_delay"),
        ("weak", "weak_propagated"),
        ("self_lag", "self_input"),
    ):
        np.testing.assert_allclose(summaries[a]["energy"], summaries[b]["energy"], atol=1e-12)
    np.testing.assert_allclose(innovation(keep), innovation(clean), atol=1e-12)
    np.testing.assert_allclose(
        innovation(late) - innovation(clean), (delay(p, lag + 4) - delay(p, lag))[lag:], atol=1e-12
    )
    for i in range(T - 32, T):
        np.testing.assert_allclose(
            own[i, -1] - PHI * ((1 - pulse[i]) * own[i - 1, -1] + pulse[i] * own[i - 4, -1]),
            eps[64 + i, -1],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            ctrl[i, -1] - PHI * ctrl[i - 1, -1] - amplitude * p[i], eps[64 + i, -1], atol=1e-12
        )
    return variants, summaries, (j, r)
