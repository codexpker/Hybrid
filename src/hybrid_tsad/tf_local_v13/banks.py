"""Build the predeclared paired background panels without inspecting model scores."""

import numpy as np

from ..lag_masked import guided_synthetic as g
from ..tf_choice.banks import timing as past_timing
from ..tf_choice.banks import weak as past_weak
from .plan import ROOT, read, sha


def weak(name, k):
    if name != "v13":
        return past_weak(name, k)
    record = read(ROOT / "lock.json")["bank"]["weak"]
    x, order = g.batch(record["start"] + k * 100000, record["n"], k)
    assert sha(x.tobytes()) == record["hashes"][k][0]
    lengths = (8,) if name in ("historical", "dev") else (8, 6, 12)
    y = [x.astype("float32")]
    for length in lengths:
        for sign in (1, -1):
            y.append(g.edit(x, order[:, [0, 4]], sign * 0.35 * g.STRATA[k][1], length))
    return np.stack(y).transpose(0, 1, 3, 2).copy(), order[:, 4]


def timing(name, k, bank):
    if name != "v13":
        return past_timing(name, k, bank)
    record = read(ROOT / "lock.json")["bank"]["lag"]
    n = record["n"]
    x, order = g.batch(record["start"] + bank * 100000, n, k)
    lag, sigma = g.STRATA[k]
    assert sha(x.tobytes()) == record["hashes"][bank][k]
    driver = 2 * np.exp(-(((np.arange(384) - (379 - lag)) / 4) ** 2))
    pulses = (driver, np.r_[np.zeros(3), driver[:-3]])
    cells = []
    for a, b in ((0, 0), (1, 1), (0, 1), (1, 0)):
        cell = x.copy()
        cell[np.arange(n), :, order[:, 0]] += pulses[a][-192:]
        cell[np.arange(n), :, order[:, 4]] += 0.8 * np.roll(pulses[b], lag)[-192:]
        cells.append(cell.astype("float32"))
    cells = np.stack(cells)
    assert np.array_equal(np.sort(cells[:2], axis=0), np.sort(cells[2:], axis=0))
    return cells.transpose(0, 1, 3, 2).copy(), order[:, 4]
