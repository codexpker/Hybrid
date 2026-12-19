"""Deterministic, index-addressable sampling. No target annotations."""

import hashlib
import numpy as np
from torch.nn import functional as F
from ..conditional_local_events.events import background, event, quartet
from ..tf_balance.sampling import grid, PHASE
from ..lag_masked.data import Source
from ..tf_pool.common import CFG
from .plan import sha


def normal_plan(seed):
    src = Source()
    plan, h = src.schedule(seed, "adapt", 2000, 8)
    assert h == CFG["dn"][str(seed)]["plan"]
    return src, plan, h


def generator(seed, i, part):
    return np.random.default_rng(np.random.SeedSequence([seed, i, part]))


def make(groups, seed, i):
    kind = i % 5
    cycle = i // 5
    bg, sign, edit = [generator(seed, i, t) for t in range(3)]
    d = kind if kind < 2 else (cycle % 3 if kind == 2 else 2)
    rows = []
    skips = 0
    hashes = []
    meta = []
    for j in range(4 if kind < 3 else 2):
        # Within each six-cycle block, stagger phase and polarity across positions.
        phase = (cycle + j) % 3
        polarity = (-1, 1)[(cycle + j) % 2]
        while True:
            x, m = background(groups, bg, d)
            r = m["r"]
            if not np.isfinite(x[r, -1]):
                skips += 1
                continue
            if kind == 4:
                u = cycle * 2 + j
                if (m["lag"], m["sigma"]) != (
                    (4, 8, 16)[(u // 2) % 3],
                    (0.04, 0.4)[(u // 6) % 2],
                ):
                    continue
            if kind < 2:
                a, _, _, info = event(
                    x, m, edit, ("start", "prefix", "full")[phase], polarity
                )
                rec = event(x, m, edit, "recovery", int(sign.choice([-1, 1])))[0]
                if not np.isfinite(a[info["channels"], -1]).all() or not np.any(
                    np.isfinite(rec) & (rec != x)
                ):
                    skips += 1
                    continue
                block = [x, a, rec]
            elif kind == 2:
                block = [x] + [event(x, m, edit, "weak", s)[0] for s in (1, -1)]
            elif kind == 3:
                cells = quartet(x, m, edit)
                assert [(a[3]["send"], a[3]["receive"]) for a in cells] == [
                    (0, 0),
                    (3, 3),
                    (0, 3),
                    (3, 0),
                ]
                block = [a[0] for a in cells]
                assert np.array_equal(block[2][r], block[1][r]) and np.array_equal(
                    block[3][r], block[0][r]
                )
            else:
                phase = (u // 12) % 3
                lo, hi = PHASE[phase]
                block = [
                    a[0]
                    for a in grid(
                        x,
                        m,
                        int(edit.integers(lo, hi + 1)),
                        (-1, 1)[u % 2] * edit.uniform(2, 6),
                    )
                ]
            if any(np.array_equal(x, y, equal_nan=True) for y in block if y is not x):
                skips += 1
                continue
            assert (
                all(y[r, -1] != x[r, -1] for y in block[1 : (3 if kind == 2 else 2)])
                if kind < 3
                else True
            )
            hashes.append(sha(x.tobytes()))
            rows.extend(block)
            meta.append((d, kind, phase, m.get("lag"), m.get("sigma")))
            break
    return np.stack(rows), skips, hashes, meta


def objective(scores, kind):
    z = scores.view(-1, 3 if kind < 3 else 4)
    if kind == 2:
        return F.softplus(z[:, :1] - z[:, 1:]).mean()
    if kind < 2:
        positive = z[:, 1:2]
        negative = z[:, ::2]
        ref = z[:, :1]
    else:
        positive = z[:, 2:]
        negative = z[:, :2]
        ref = negative.flip(1) if kind == 3 else negative[:, 1:2]
    q = F.softplus(ref - positive).mean()
    g = (F.softplus(-positive).mean() + F.softplus(negative).mean()) * 0.5
    return (g + q) * 0.5


def stream(seed, count, consume=lambda i, x: None):
    groups = Source().groups["fit"]
    h = hashlib.sha256()
    skipped = 0
    ids = set()
    strata = set()
    for i in range(count):
        x, n, keys, meta = make(groups, seed, i)
        h.update(x.tobytes())
        skipped += n
        ids.update(keys)
        if i % 5 == 4:
            strata.update((m[2], m[3], m[4]) for m in meta)
        consume(i, x)
    assert len(strata) == 18
    return dict(
        seed=seed, sha=h.hexdigest(), invalid=skipped, unique=len(ids), grid=len(strata)
    ), ids
