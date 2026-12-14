"""Fitted links and paired edits on actual normal histories. No generator identities in scoring."""

import sys

import numpy as np
import pandas as pd
import torch

from .data import Source
from .fusion_normal import OUT, Target, calib, forward, save, setup, tasks
from .fusion_score import calibrated
from .guided_metrics import compare


def moments(records, lag):
    # Never concatenate across the lag boundary. Two chronological fits.
    n = sum(len(x) - lag for x in records)

    def stats(x):
        a, b = x[:-lag].astype(float), x[lag:].astype(float)
        return (a.sum(0), b.sum(0), (a * a).sum(0), (b * b).sum(0), a.T @ b)

    u, v, p, q, r = map(sum, zip(*(stats(x) for x in records)))
    u, v = u / n, v / n
    xx = (p / n - u * u)[:, None]
    yy = (q / n - v * v)[None, :]
    cov = r / n - u[:, None] * v[None, :]
    corr = np.where(
        (xx > 1e-6) & (yy > 1e-6), cov / np.maximum(xx * yy, 1e-18) ** 0.5, 0
    )
    np.fill_diagonal(corr, 0)
    return corr, xx[:, 0], yy[0], cov


def identify(records):
    halves = [[], []]
    for i, x in enumerate(records):
        if len(records) > 1:
            halves[int(i >= len(records) // 2)].append(x)
        else:
            halves[0].append(x[: len(x) // 2])
            halves[1].append(x[len(x) // 2 :])
    best = (-1,)
    for lag in [4, 8, 16]:
        a, b = [moments(g, lag)[0] for g in halves]
        valid = np.minimum(abs(a), abs(b)) * (a * b > 0)
        s, r = np.unravel_index(valid.argmax(), valid.shape)
        if valid[s, r] > best[0]:
            best = (valid[s, r], lag, s, r, a[s, r], b[s, r])
    strength, lag, s, r, a, b = best
    row = dict(lag=lag, sender=s, receiver=r, rho1=a, rho2=b, minimum=strength)
    if strength < 0.3:
        return row
    corr, xx, yy, cov = moments(records, lag)
    beta = cov[s, r] / xx[s]
    z = np.abs(corr[s]).copy()
    z[[s, r]] = -1
    third = z.argmax()
    row.update(
        beta=beta,
        third=third,
        third_sign=1 if corr[s, third] >= 0 else -1,
        third_scale=yy[third] ** 0.5,
        sd=xx[s] ** 0.5,
        sigma=max(1e-6, yy[r] - cov[s, r] * beta) ** 0.5,
    )
    return row


def prepare(task):
    if task in ("TEP", "HAI"):
        src = Source()
        d = int(task == "HAI")
        records = src.groups["fit"][d]
        es = src.panel("select", d)
        ids, ends = map(
            np.asarray,
            zip(*(es[i] for i in np.linspace(0, len(es) - 1, 96, dtype=int))),
        )
        x = src.windows(d, ids, ends, "select")
    else:
        fit, val = Target(task).normal()
        records = [fit]
        ends = np.linspace(191, len(val) - 1, min(96, len(val) - 191), dtype=int)
        ids = np.zeros_like(ends)
        x = val[ends[:, None] + np.arange(-191, 1)]
    return identify(records), x, ids, ends


def edit(x, p):
    y = x.copy()
    # Matched signed smooth eight-point pulse, peak two FIT standard deviations.
    pulse = np.sin((np.arange(8) + 0.5) * np.pi / 8)
    drive = 2 * p["sd"] * pulse / pulse.max()

    def plus(i, j, flip=1, multi=False):
        z = x.copy()
        start = 180 - p["lag"] + 4 * i
        end = 180 + 4 * j
        z[:, start : start + 8, p["sender"]] += drive
        z[:, end : end + 8, p["receiver"]] += drive * p["beta"] * flip
        if multi:
            z[:, end : end + 8, p["third"]] += (
                drive / p["sd"] * p["third_scale"] * p["third_sign"]
            )
        return z

    plusweak = x.copy()
    plusweak[:, -8:, p["receiver"]] += 0.35 * p["sigma"]
    y[:, -8:, p["receiver"]] -= 0.35 * p["sigma"]
    cells = np.stack(
        [
            x,
            plus(0, 0),
            plus(1, 1),
            plus(0, 1),
            plus(1, 0),
            plusweak,
            y,
            plus(1, 1, multi=True),
            plus(1, 1, -1),
        ]
    )
    assert np.array_equal(cells[1, :, :, p["receiver"]], cells[4, :, :, p["receiver"]])
    assert np.array_equal(cells[2, :, :, p["sender"]], cells[4, :, :, p["sender"]])
    return cells


@torch.no_grad()
def run(task):
    dst = OUT / "background"
    dst.mkdir(parents=True, exist_ok=True)
    path = dst / (task + ".csv")
    if path.exists():
        return
    p, x, ids, ends = prepare(task)
    pd.DataFrame([dict(task=task, windows=len(x), **p)]).to_csv(
        dst / (task + ".link"), index=False
    )
    if "beta" not in p:
        return
    ref = dict(np.load(OUT / "ref/source.npz"))
    outputs = {}
    for tag in ("C", "B1", "OLS"):
        par = calib(tag)
        for part in torch.as_tensor(
            edit(x, p).reshape(-1, 192, x.shape[-1]), device="cuda"
        ).split(32):
            for k, v in forward(part, tag, [("_a2", par)]).items():
                outputs.setdefault(k, []).append(v)
    data = {k: torch.cat(v).cpu().numpy() for k, v in outputs.items()}
    vals, cuts, g = calibrated(ref, data, ("B1", "OLS"), False)
    save(
        path.with_suffix(".npz"),
        dict(**vals, ids=ids, ends=ends, R=data["R"], gate=g["B1"]),
    )
    rows = []
    for name, v in vals.items():
        a = v.reshape(9, -1)
        for contrast, normal, event in [
            ("common", a[0], a[1:3]),
            ("timing", a[1:3], a[3:5]),
            ("weak", a[0], a[5:7]),
            ("multi", a[0], a[7]),
            ("gain_reversal", a[2], a[8]),
        ]:
            rows.append(
                dict(
                    task=task,
                    method=name,
                    contrast=contrast,
                    **compare(normal.ravel(), event.ravel(), cuts[name]),
                )
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    print(task, flush=True)


if __name__ == "__main__":
    setup(2025)
    worker, count = map(int, sys.argv[1:])
    for task in (["TEP", "HAI"] + tasks())[worker::count]:
        run(task)
