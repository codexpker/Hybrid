"""Build the predeclared paired background panels without inspecting model scores."""

import numpy as np
from ..lag_masked import guided_synthetic as g
from ..tf_sender.diagnostics import controls
from ..conditional_response.diagnostics import samples
from ..tf_five.plan import ROOT, read, sha


from .plan import ROOT as CURRENT


def weak(name, k):
    lock = read(ROOT / "lock.json")
    start, n = (1210000000, 2048) if name == "fresh" else lock["weak"][name]
    x, order = g.batch(start + k * 100000, n, k)
    assert sha(x.tobytes()) == (
        read(CURRENT / "lock.json")["controls"]["sha"]["v11weak" + str(k)][0]
        if name == "fresh"
        else lock["banks"][name + str(k)]
    )
    lengths = (8,) if name in ("historical", "dev") else (8, 6, 12)
    y = [x.astype("float32")]
    for length in lengths:
        for sign in (1, -1):
            y.append(g.edit(x, order[:, [0, 4]], sign * 0.35 * g.STRATA[k][1], length))
    return np.stack(y).transpose(0, 1, 3, 2).copy(), order[:, 4]


def timing(name, k, bank):
    lock = read(ROOT / "lock.json")
    start, n = (
        (1310000000 + bank * 100000, 96)
        if name == "fresh"
        else lock["timing"][name][bank]
    )
    lag, sigma = g.STRATA[k]
    x, order = g.batch(start, n, k)
    if name == "fresh":
        assert (
            sha(x.tobytes())
            == read(CURRENT / "lock.json")["controls"]["sha"]["v11lag" + str(bank)][k]
        )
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
    if name == "old":
        g.timing.CLEAN = (*g.timing.CLEAN[:2], 2026137000)
        g.timing.BANKS = (*g.timing.BANKS[:2], ("confirm", 2026135000, 2026136000))
        a, p, *_ = g.timing.inputs(bank, lag, sigma)
        assert np.array_equal(a[:4], cells) and np.array_equal(p.argsort(1), order)
    return cells.transpose(0, 1, 3, 2).copy(), order[:, 4]


def other():
    items = list(controls())
    counter = {"normal": 0, "legal_step": 0}
    for kind, x, m in samples(None, 2):
        if kind in counter:
            items.append((x, m, counter[kind], 0, "step", kind))
            counter[kind] += 1
    return (
        np.stack([t[0] for t in items]),
        np.array([t[1]["r"] for t in items]),
        np.asarray([t[2:] for t in items]),
    )
