"""Independent source-only draws. All arrays use channel, time order."""

import numpy as np
import torch
from ..conditional_local.semantic_data import Batch

PHASES = ("start", "prefix", "full", "recovery")
T = np.arange(-191, 1)


def interval(rng, phase):
    if phase == "start":
        return 1 - int(rng.integers(1, 33)), int(rng.integers(1, 384))
    if phase == "prefix":
        return -int(rng.integers(32, 191)), int(rng.integers(1, 384))
    if phase == "full":
        return -int(rng.integers(191, 513)), int(rng.integers(1, 384))
    if phase == "recovery":
        end = -int(rng.integers(0, 32))
        return end - int(rng.integers(8, 385)), end
    if phase == "weak":
        return -7, 1
    raise ValueError(phase)


def background(groups, rng, domain):
    if domain < 2:
        records = groups[domain]
        a = records[rng.integers(len(records))]
        i = rng.integers(len(a) - 191)
        x = a[i : i + 192].T.copy().astype("float32")
        r = int(rng.integers(len(x)))
        return x, dict(
            domain=domain,
            r=r,
            sigma=max(0.01, float(np.diff(x[r, :160]).std() / np.sqrt(2))),
        )
    lag = int(rng.choice([4, 8, 16]))
    sigma = float(rng.choice([0.04, 0.4]))
    drive = rng.normal(size=(4, 224))
    follow = 0.8 * drive[:, 32 - lag : 224 - lag] + sigma * rng.normal(size=(4, 192))
    perm = rng.permutation(8)
    d, r = perm.argsort()[[0, 4]]
    x = np.concatenate([drive[:, 32:], follow])[perm].astype("float32")
    return x, dict(domain=2, d=int(d), r=int(r), lag=lag, sigma=sigma)


def coordinated(x, meta, rng):
    # A legal change can last throughout the reference prefix.
    start = int(rng.integers(-384, -meta["lag"] + 1))
    amp = float(rng.choice([-1, 1]) * rng.uniform(2, 6))
    y = x.copy()
    y[meta["d"]] += amp * (T >= start)
    y[meta["r"]] += 0.8 * amp * (T >= start + meta["lag"])
    return y, dict(meta, legal_start=start, legal_amp=amp)


def normal(x, meta):
    return (
        x,
        x,
        np.zeros_like(x),
        dict(
            meta,
            kind="normal",
            origin="real_normal" if meta["domain"] < 2 else "synthetic_control",
        ),
    )


def event(x, meta, rng, phase, sign):
    start, end = interval(rng, phase)
    active = (T >= start) & (T < end)
    y = x.copy()
    labels = np.zeros_like(x)
    weak = phase == "weak"
    amp = sign * (0.35 * meta["sigma"] if weak else float(rng.uniform(1, 6)))
    ids = [meta["r"]]
    if not weak and meta["domain"] < 2 and rng.random() < 0.5:
        ids.extend(
            rng.choice(
                np.delete(np.arange(len(x)), meta["r"]),
                size=int(rng.integers(1, 6)),
                replace=False,
            ).tolist()
        )
    y[ids] += amp * active
    labels[ids] = active
    origin = "real_proxy" if meta["domain"] < 2 else "synthetic_edit"
    return (
        y,
        x,
        labels,
        dict(
            meta,
            kind=phase,
            origin=origin,
            start=start,
            end=end,
            amplitude=amp,
            channels=ids,
        ),
    )


def quartet(x, meta, rng):
    # Identical marginals across classes, no shifted array wrap or splice.
    lag = meta["lag"]
    center = -int(rng.integers(3, 8))
    amount = float(rng.choice([-1, 1]) * rng.uniform(1.5, 4))
    width = float(rng.uniform(3, 6))

    def pulse(t):
        return amount * np.exp(-(((t - center) / width) ** 2))

    rows = []
    for send, receive, kind in [
        (0, 0, "normal"),
        (3, 3, "normal"),
        (0, 3, "late"),
        (3, 0, "early"),
    ]:
        y = x.copy()
        y[meta["d"]] += pulse(T + lag - send)
        ref = y.copy()
        ref[meta["r"]] += 0.8 * pulse(T - send)
        y[meta["r"]] += 0.8 * pulse(T - receive)
        label = np.zeros_like(x)
        if send != receive:
            label[meta["r"]] = (
                np.maximum(abs(pulse(T - send)), abs(pulse(T - receive)))
                > abs(amount) * 1e-5
            )
        rows.append(
            (
                y,
                ref,
                label,
                dict(
                    meta,
                    kind=kind,
                    send=send,
                    receive=receive,
                    center=center,
                    width=width,
                    amplitude=amount,
                    origin="synthetic_control" if send == receive else "synthetic_edit",
                ),
            )
        )
    return rows


def pack(rows, device):
    x, ref, y, meta = zip(*rows)

    def tensor(a):
        return torch.as_tensor(np.stack(a), device=device)

    t = tensor(x)
    return Batch(t, tensor(ref), tensor(y), t.isfinite(), list(meta))


def sample(groups, rng, i, device="cuda"):
    domain = i % 3
    cycle = i // 3
    rows = []
    if domain == 2 and cycle % 2 == 0:
        for _ in range(2):
            rows.extend(quartet(*background(groups, rng, domain), rng))
    else:
        for j, phase in enumerate(("start", "prefix", "full", "weak")):
            x, meta = background(groups, rng, domain)
            if domain == 2 and j != 3:
                x, meta = coordinated(x, meta, rng)
            control = (
                event(x, meta, rng, "recovery", rng.choice([-1, 1]))
                if j == cycle % 4
                else normal(x, meta)
            )
            rows.extend(
                [
                    control,
                    event(
                        x,
                        meta,
                        rng,
                        phase,
                        1 if (cycle // (2 if domain == 2 else 1) + j) % 2 else -1,
                    ),
                ]
            )
    return pack(rows, device)
