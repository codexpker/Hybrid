"""Materialize exactly paired normal and crossed inputs with a visible-prefix witness."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import sys
import time
import numpy as np

from ..model import evaluation_masks
from ..time_generic_attribution.design import digest, info, put
from .design import CFG, BANK, NAMES, PLAN

ROLES = ("fit", "seen", "held")
LAGS = np.array(CFG["lag"])
T = np.arange(160)
SHIFT = T[None, :] - LAGS[:, None]


def schedule(role, d):
    r = 10 * ROLES.index(role) + d
    n = CFG["fit_per_source"] if role == "fit" else CFG["select_per_source_offset_set"]
    shuf = CFG["shuffle_base"] + r
    sample = CFG["sample_base"] + r
    order = np.random.default_rng(shuf).permutation(n)
    offset = np.array(CFG["offsets"][role])[order % 3]
    return shuf, sample, offset, (order // 3) % 6


@lru_cache(None)
def masks(c):
    return evaluation_masks(c).numpy().repeat(16, axis=-1)


@lru_cache(maxsize=1600)
def support(c, g, i):
    h = masks(c)[g]
    # Choose the orientation in which i's last sample is hidden.
    visible = h != h[i, -1]
    assert not visible[i, -1]
    common = (
        visible[:, SHIFT].transpose(1, 2, 0)
        & visible[i, :160][None, :, None]
        & (SHIFT >= 0)[:, :, None]
    )
    common[:, :, i] = False
    count = common.sum(1)
    a, b = np.where(count >= CFG["min_support"])
    joint = common[a, :, b]
    return a, b, joint, count[a, b]


def witness(w, g, i):
    # Ragged joint supports, re-centered separately for each candidate and clean window.
    a, b, joint, n = support(w.shape[-1], g, i)
    if not len(n):
        return None
    y = w[:, :160, i].astype("d")[:, None, :] * joint
    x = w[:, SHIFT[a].clip(min=0), b[:, None]].astype("d") * joint
    x -= joint * (x.sum(2) / n)[:, :, None]
    y -= joint * (y.sum(2) / n)[:, :, None]
    xx = np.einsum("ijk,ijk->ij", x, x)
    yy = np.einsum("ijk,ijk->ij", y, y)
    ok = (np.minimum(xx, yy) > CFG["min_ss"]).all(0)
    rho = np.einsum("ijk,ijk->ij", x, y) / np.sqrt(np.maximum(xx * yy, 1e-30))
    ok &= rho[0] * rho[1] > 0
    strength = np.where(ok, np.min(np.abs(rho), axis=0), 0)
    j = int(strength.argmax())
    if strength[j] < CFG["min_corr"]:
        return None
    return int(b[j]), int(LAGS[a[j]]), int(n[j]), float(rho[0, j]), float(rho[1, j])


def quartet(w, i):
    assert w.shape[:2] == (2, 192)
    q = w[[0, 1, 0, 1]].copy()
    q[2:, :, i] = w[::-1, :, i]
    idx = np.arange(w.shape[2]) != i
    assert np.array_equal(q[2:, :, idx], q[:2, :, idx])
    assert np.array_equal(q[2:, :, i], q[1::-1, :, i])
    assert np.array_equal(np.fft.rfft(q[2:, :, i]), np.fft.rfft(q[1::-1, :, i]))
    return q


def folder(d, role):
    return BANK / NAMES[d] / role


def bank(d, role, verify=False):
    p = folder(d, role)
    meta = info(p / "done.json")
    assert meta["contract"] == digest(PLAN)
    if verify:
        for f, h in meta["files"].items():
            assert digest(p / f) == h
    return np.load(p / "x.npy", mmap_mode="r")


def construct(d, role, src):
    from ..correspondence_data import generated
    from ..data import write

    start = time.monotonic()
    p = folder(d, role)
    if (p / "done.json").exists():
        bank(d, role, True)
        return
    p.mkdir(parents=True, exist_ok=True)
    shuf, sample, offset, layer = schedule(role, d)
    rng = np.random.default_rng(sample)
    real = d < 2
    records = src.groups["fit" if role == "fit" else "select"][d] if real else None
    c = records[0].shape[1] if real else 8
    base = CFG["synth_records_base"] + ROLES.index(role) * CFG["synth_role_stride"]
    n = len(layer)
    data = np.lib.format.open_memmap(
        p / "x.npy", mode="w+", dtype="<f4", shape=(n, 4, 192, c)
    )
    counts = Counter()
    rows = []
    tries = 0
    for q, (delta, k) in enumerate(zip(offset, layer)):
        g = (q // 2) % 5
        while True:
            assert tries < CFG["synth_role_stride"]
            rid = int(rng.integers(len(records))) if real else base + tries
            x = records[rid] if real else generated(rid, int(k))
            tries += 1
            t = int(rng.integers(0 if real else 192, len(x) - 192 - delta + 1))
            assert t >= (0 if real else 192) and t + 192 + delta <= len(x)
            w = np.stack([x[t : t + 192], x[t + delta : t + delta + 192]]).astype("f")
            assert np.isfinite(w).all()
            live = np.flatnonzero(w.std(1).min(0) > CFG["live_std"])
            if not len(live):
                counts[delta, -1, "constant"] += 1
                continue
            i = int(rng.choice(live))
            mse = float(np.mean((w[0, :, i] - w[1, :, i]) ** 2))
            if mse <= CFG["min_difference_mse"]:
                counts[delta, i, "unchanged"] += 1
                continue
            edge = witness(w, g, i)
            if edge is None:
                counts[delta, i, "unsupported"] += 1
                continue
            sender, lag, support_n, rho_e, rho_l = edge
            assert i != sender
            counts[delta, i, "accepted"] += 1
            data[q] = quartet(w, i)
            rows.append(
                dict(
                    q=q,
                    attempt=tries - 1,
                    group=g,
                    record=rid,
                    t=t,
                    delta=delta,
                    end_exclusive=t + delta + 192,
                    record_length=len(x),
                    layer="" if real else int(k),
                    receiver=i,
                    sender=sender,
                    lag=lag,
                    n=support_n,
                    rho_E=rho_e,
                    rho_L=rho_l,
                    difference_mse=mse,
                )
            )
            break
    data.flush()
    put(p / "index.csv", rows)
    put(
        p / "counts.csv",
        (
            dict(
                delta=a,
                receiver=i,
                proposed=sum(
                    counts[a, i, f]
                    for f in ("constant", "unchanged", "unsupported", "accepted")
                ),
                constant=counts[a, i, "constant"],
                unchanged=counts[a, i, "unchanged"],
                unsupported=counts[a, i, "unsupported"],
                accepted=counts[a, i, "accepted"],
            )
            for a in sorted(set(offset))
            for i in range(-1, c)
        ),
    )
    files = {f: digest(p / f) for f in ["x.npy", "index.csv", "counts.csv"]}
    result = dict(
        source=NAMES[d],
        role=role,
        accepted=n,
        attempts=tries,
        channels=c,
        files=files,
        contract=digest(PLAN),
        shuffle_seed=shuf,
        sample_seed=sample,
        normal_record_base=None if real else base,
        mask_sha=sha256(masks(c).tobytes()).hexdigest(),
        seconds=time.monotonic() - start,
    )
    write(p / "done.json", result)
    print(NAMES[d], role, n, tries, result["seconds"], files["x.npy"][:10], flush=True)


if __name__ == "__main__":
    from ..data import Source

    d = int(sys.argv[1])
    src = Source() if d < 2 else None
    for role in ROLES:
        construct(d, role, src)
