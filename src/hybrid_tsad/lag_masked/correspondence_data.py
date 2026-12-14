"""Normal-only pair plans. A pair keeps its channel order throughout."""

import numpy as np
from .data import Source, write, digest
from .weak_readout import STRATA
from .correspondence_predict import ROOT


def generated(seed, k):
    rng = np.random.default_rng(seed)
    lag, sig = STRATA[k]
    x = rng.normal(size=(768, 4))
    y = 0.8 * np.roll(x, lag, axis=0) + sig * rng.normal(size=x.shape)
    return np.column_stack([x, y])[:, rng.permutation(8)].astype("f")


def paired(x, rng):
    # Draw one anchor, then a close mate among four nonoverlapping windows.
    t = len(x)
    a = int(rng.integers(0, t - 383))
    bs = rng.integers(a + 192, t - 191, 4)
    ids = np.r_[a, bs]
    z = x[ids[:, None] + np.arange(192)]
    features = np.concatenate([z.mean(1), z.std(1)], 1)
    dist = ((features[1:] - features[0]) ** 2).mean(1)
    i = dist.argmin()
    return z[[0, i + 1]].astype("f"), a, int(bs[i]), float(dist[i])


def choose(x, rng):
    # Common sender and lag must predict the receiver in BOTH clean prefixes.
    n, c = x.shape[1:]
    live = (x.std(1).min(0) > 0.001) & (np.mean((x[0] - x[1]) ** 2, 0) > 1e-6)
    z = x[:, :160].astype(float)

    def standard(v):
        v = v - v.mean(1, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)

    y = standard(z[:, 32:])
    src = standard(
        np.concatenate(
            [z[:, 32 - lag : 160 - lag] for lag in (0, 1, 2, 4, 8, 16, 32)], 2
        )
    )
    ra, rb = (y.transpose(0, 2, 1) @ src).reshape(2, c, 7, c)
    support = np.where(ra * rb > 0, np.minimum(abs(ra), abs(rb)), 0.0)
    support *= ~np.eye(c, dtype=bool)[:, None, :]
    strength = support.max((1, 2))
    allowed = np.flatnonzero(live & (strength >= 0.3))
    if not len(allowed):
        return None
    i = int(rng.choice(allowed[np.argsort(strength[allowed])[-3:]]))
    return i, strength[i]


def edit(x, idx, noise):
    # x=(pairs,2,W,C), noise independent and shared across no training roles.
    n = len(x)
    take = np.arange(n)
    v = x[take, :, :, idx]
    y = x.copy()
    y[take, :, :, idx] = v[:, ::-1]
    assert np.array_equal(y[take, :, :, idx][:, ::-1], v)
    assert np.array_equal(np.sort(x, axis=1), np.sort(y, axis=1))
    delta = v[:, ::-1] - v
    z = noise * (delta != 0)
    mag = np.linalg.norm(delta, axis=-1, keepdims=True)
    z = z * (mag / np.linalg.norm(z, axis=-1, keepdims=True))
    generic = x.copy()
    generic[take, :, :, idx] = v + z
    assert np.isfinite(generic).all() and (mag > 0).all()
    return y, generic


def prepare(kind):
    root = ROOT / kind
    root.mkdir(exist_ok=True, parents=True)
    real = kind == "real"
    src = Source() if real else None
    for role, count in [("fit", 4000), ("select", 256)]:
        for d in range(2 if real else 1):
            path = root / f"{role}{d}.npz"
            if path.exists():
                continue
            base = (86100000 if role == "fit" else 86200000) + d * 20000
            rng = np.random.default_rng(base)
            rows = []
            bg = []
            tries = 0
            while len(rows) < count:
                k = len(rows) % 6
                if real:
                    records = src.groups[role][d]
                    rid = int(rng.integers(len(records)))
                    x = records[rid]
                else:
                    rid = base + tries
                    x = generated(rid, k)
                tries += 1
                assert tries < 19000
                w, a, b, dist = paired(x, rng)
                pick = choose(w, rng)
                if pick is None:
                    continue
                ch, rel = pick
                rows.append([rid, a, b, ch, dist, rel])
                bg.append(w)
            ids = np.array(rows)
            w = np.stack(bg)
            ch = ids[:, 3].astype(int)
            feat = []
            for j in range(0, count, 64):
                part = w[j : j + 64]
                swap, noise = edit(
                    part,
                    ch[j : j + 64],
                    np.random.default_rng(33000000 + base + j)
                    .normal(size=part.shape[:3])
                    .astype("f"),
                )
                # Involution at the selected channel proves exact trajectory and spectrum pairing.
                spec = np.fft.rfft(
                    part[np.arange(len(part)), :, :, ch[j : j + 64]], axis=-1
                )
                vs = np.fft.rfft(
                    swap[np.arange(len(part)), :, :, ch[j : j + 64]], axis=-1
                )
                assert np.array_equal(spec[:, ::-1], vs)
                for y in [swap, noise]:
                    u = y - part
                    feat.append(
                        [
                            len(y),
                            np.sqrt(np.mean(u.astype(float) ** 2)),
                            np.abs(u).mean(),
                            np.abs(u).max(),
                            (u != 0).sum(),
                        ]
                    )
            feat = np.array(feat).reshape(-1, 2, 5)
            assert (ids[:, 2] - ids[:, 1] >= 192).all()
            assert np.allclose(feat[:, 0, 1], feat[:, 1, 1], rtol=2e-5)
            np.savez(path, info=ids, base=base)
            write(
                path.with_suffix(".json"),
                dict(
                    sha=digest(path),
                    accepted=count,
                    attempts=tries,
                    domain=d,
                    role=role,
                    kind=kind,
                    mean_distance=float(ids[:, 4].mean()),
                    support=float(ids[:, 5].mean()),
                    changed=[int(v) for v in feat[:, :, 4].sum(0)],
                    rms=np.sqrt(
                        np.average(feat[:, :, 1] ** 2, axis=0, weights=feat[:, 0, 0])
                    ).tolist(),
                    mae=np.average(
                        feat[:, :, 2], axis=0, weights=feat[:, 0, 0]
                    ).tolist(),
                    peak=feat[:, :, 3].max(0).tolist(),
                ),
            )
            print(path, tries, flush=True)


def batches(kind, role, d, n):
    path = ROOT / kind / f"{role}{d}.npz"
    with np.load(path) as z:
        info = z["info"]
        seed = int(z["base"])
    records = Source().groups[role][d] if kind == "real" else None
    stream = np.concatenate(
        [
            np.random.default_rng(33000000 + seed + pos).normal(size=(64, 2, 192))
            for pos in range(0, len(info), 64)
        ]
    ).astype("f")
    for j in range(0, len(info), n):
        w = []
        for i, (rid, a, b) in enumerate(info[j : j + n, :3].astype(int)):
            x = records[rid] if records is not None else generated(rid, (i + j) % 6)
            w.append(np.stack([x[a : a + 192], x[b : b + 192]]))
        clean = np.stack(w).astype("f")
        noise = stream[j : j + len(w)]
        yield (clean, *edit(clean, info[j : j + n, 3].astype(int), noise))


if __name__ == "__main__":
    for kind in ["real", "syn"]:
        prepare(kind)
