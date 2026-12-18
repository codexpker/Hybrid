"""Replay the parent generator including discarded batches. Never touch query data."""

from collections import Counter
from itertools import product
import hashlib
import numpy as np
from ..conditional_local_events.events import T, background, normal, event, pack, sample

CONFIG = dict(
    version=1,
    seed=2025,
    steps=1200,
    batch=8,
    lr=1e-4,
    wd=1e-4,
    clip=1.0,
    coefficient=0.5,
    parent="f03fe30e57b05adc53c22859df6eb7953ae2801a",
    sha="359c6e997ef6d45210af81d3406b203cc8be65e7276b2054ccaa2a1a34a45154",
    shared=81218101,
    design=81218102,
    step=81218103,
    weak=81218104,
    direction=81218105,
    shuffle=81218106,
    dropout=81219000,
    ramp=81218107,
)
PHASE = ((-31, 0), (-190, -32), (-384, -191))


def design(rng):
    cells = []
    for i, j, k in product(range(3), range(3), range(2)):
        count = 5 + int((i + j) % 2 == k or (i, j, k) == (2, 2, 1))
        for sign in [-1, 1]:
            cells.extend([(i, (4, 8, 16)[j], (0.04, 0.4)[k], sign)] * count)
    rng.shuffle(cells)
    assert len(cells) == 200
    return iter(cells)


def grid(x, m, tau, a, rise=1):
    def profile(t):
        return np.clip((t - tau + 1) / rise, 0, 1)

    d, r = m["d"], m["r"]
    joint = x.copy()
    joint[d] += a * profile(T + m["lag"])
    joint[r] += 0.8 * a * profile(T)
    receive = x.copy()
    receive[r] = joint[r]
    drive = x.copy()
    drive[d] = joint[d]
    label = np.zeros_like(x)
    label[r] = T >= tau
    info = dict(m, start=tau, amplitude=a)
    rows = [
        normal(x, info),
        normal(joint, info),
        (receive, x, label, dict(info, kind="R-only", origin="synthetic_edit")),
        (drive, joint, label, dict(info, kind="D-only", origin="synthetic_edit")),
    ]
    assert np.array_equal(receive[r], joint[r]) and np.array_equal(drive[r], x[r])
    assert np.array_equal(receive[d], x[d]) and np.array_equal(drive[d], joint[d])
    assert np.array_equal(
        np.sort([x, joint], axis=0), np.sort([receive, drive], axis=0)
    )
    return rows


def replacement(cell, streams, counts):
    phase, lag, sig, sign = cell
    rng = streams["step"]
    while True:
        x, m = background(None, rng, 2)
        if (m["lag"], m["sigma"]) == (lag, sig):
            break
    lo, hi = PHASE[phase]
    tau = int(rng.integers(lo, hi + 1))
    rows = grid(x, m, tau, sign * rng.uniform(2, 6))
    counts[str(cell)] += 1
    for s in streams["direction"].permutation([-1, 1]):
        u, b = background(None, streams["weak"], 2)
        rows.extend([normal(u, b), event(u, b, streams["weak"], "weak", int(s))])
        counts[f"new weak {s} normal {b['sigma']}"] += 1
    perm = streams["shuffle"].permutation(8)
    order = perm.argsort().tolist()
    batch = pack([rows[j] for j in perm], "cpu")
    y = batch.local_label[order].numpy()
    assert y[:2].sum() == 0 and y[2:4].sum() == 2 * (T >= tau).sum()
    assert (y[2:4, m["r"]] == (T >= tau)).all()
    assert batch.local_label[order, :, -1].amax(1).tolist() == [0, 0, 1, 1, 0, 1, 0, 1]
    for i in [5, 7]:
        z = rows[i][3]
        assert np.array_equal(y[i, z["r"]], T >= -7)
        assert abs(z["amplitude"]) == 0.35 * z["sigma"]
    return batch, order


def update(h, b):
    for t in (b.x, b.observed, b.local_label, b.normal_reference):
        h.update(t.numpy().tobytes())


def batches(groups, audit):
    streams = {
        k: np.random.default_rng(CONFIG[k])
        for k in ("shared", "design", "step", "weak", "direction", "shuffle")
    }
    cells = design(streams["design"])
    counts = Counter()
    hashes = {k: hashlib.sha256() for k in ("R", "BC", "common", "dropout")}
    indices = []
    for i in range(CONFIG["steps"]):
        old = sample(groups, streams["shared"], i, "cpu")
        if i % 6 != 2:
            c, w = old.edit_metadata[6:]
            assert w["kind"] == "weak"
            counts[f"old {i % 3} weak {np.sign(w['amplitude']):.0f} {c['kind']}"] += 1
        new, order = old, None
        if i % 6 == 5:
            new, order = replacement(next(cells), streams, counts)
            indices.append(order)
        else:
            update(hashes["common"], old)
        update(hashes["R"], old)
        update(hashes["BC"], new)
        seed = CONFIG["dropout"] + i
        hashes["dropout"].update(seed.to_bytes(8, "little"))
        yield i, old, new, order, seed
    audit.update(
        counts=dict(counts),
        indices=indices,
        hashes={k: v.hexdigest() for k, v in hashes.items()},
    )
