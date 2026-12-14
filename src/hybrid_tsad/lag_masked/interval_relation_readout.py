"""Predeclared five-view residual scan and normal-only calibration (numpy)."""

import math
import numpy as np

LENGTHS = (1, 2, 4, 8, 16, 32)
PRIMARY = (0.35, 8)


def interval_evidence(sums, cal):
    return np.abs((sums - cal["center"]) / cal["scale"])


def channels(bank, cal, read):
    if read == "interval":
        sums = bank[..., :48].reshape(*bank.shape[:-1], 8, 6)
        return interval_evidence(sums, cal).max(-1)
    if read == "absolute":
        return bank[..., 48:56]
    assert read == "official" and bank.shape[-1] == 65
    return bank[..., 56:64]


def aggregate(bank, ids, cal, read):
    local = channels(bank, cal, read)
    receiver = local[..., np.arange(len(ids)), ids[:, 1]]
    if read == "official":
        system = bank[..., 64]
        np.testing.assert_allclose(system, local.mean(-1), atol=2e-6)
    elif read == "absolute":
        system = local.mean(-1)
    else:
        system = local.max(-1)
    return np.stack([receiver, system], -1)


def normal_fit(scale, calibration, ids, network):
    assert len(scale) == len(calibration) == 12288
    v = scale[:, :48].reshape(-1, 6).astype(float)
    result = dict(center=v.mean(0), scale=v.std(0, ddof=1).clip(1e-6))
    thresholds = {}
    for name in (["official"] if network else []) + ["absolute", "interval"]:
        scores = aggregate(calibration, ids, result, name)
        rank = math.ceil(0.95 * (len(scores) + 1))
        thresholds[name] = np.sort(scores, axis=0)[rank - 1].tolist()
    return dict(
        center=result["center"].tolist(),
        scale=result["scale"].tolist(),
        thresholds=thresholds,
    )
