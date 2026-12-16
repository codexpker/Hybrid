"""Post-hoc accounting identity. No new score, rematching, or fitted decision rule.

Attribute the *existing* endpoint gap using the conditional prediction evaluated
at the mean of its fitted sender. The anchor retains the observed visibility,
edge, fit, normalization and amplitude. It is not an own-only detector.
"""

import sys

import numpy as np
import torch

from ..guided_model import best, driver, statistics
from ..relation_evidence import BS, LAGS, evaluation_masks
from .common import (
    BLOCK,
    LAYER,
    OUT,
    PLAN,
    WIDTHS,
    archive,
    axis,
    close,
    mean_event,
    signal,
    table,
    tasks,
)
from .statistics import exp_draw, intervals


def parts(x):
    b, t, c = x.shape
    m = evaluation_masks(c, x.device)
    valid = (
        (~torch.cat([m, ~m]).repeat_interleave(16, -1))
        .expand(b, -1, -1, -1)
        .reshape(-1, c, t)
    )
    y = x.mT[:, None].expand(-1, 10, -1, -1).reshape(-1, c, t) * valid
    index = (
        torch.arange(t, device=x.device) - torch.tensor(LAGS, device=x.device)[:, None]
    )
    _, j, rho, _, beta, intercept = best(statistics(y, valid, index))
    sender, ok = driver(y, valid, index, j)
    common = valid[:, :, :160] & ok[:, :, :160]
    center = (y[:, :, :160] * common).sum(-1) / common.sum(-1).clamp_min(1)
    n = valid[:, :, :160].sum(-1).clamp_min(1)
    a = y[:, :, :160]
    var = a.square().sum(-1) / n - (a.sum(-1) / n).square()
    sd = (var.clamp_min(0) * (1 - rho.square()) + 0.05**2).sqrt()
    target = x[:, -1][:, None].expand(-1, 10, -1).reshape(-1, c)

    def collect(r):
        v = r.abs().clamp_max(8) * rho.square() * ok[:, :, -1]
        last, second = v.reshape(b, 10, c).chunk(2, 1)
        return torch.where(m[None, :, :, -1], last, second).cpu().numpy()

    actual = collect((target - intercept - beta * sender[:, :, -1]) / sd)
    anchor = collect((target - center) / sd)
    return actual, anchor


def diagnostics(x, t):
    # Raw, unsigned *balance checks only*, no additional calipers or score rankings.
    pre = np.asarray(x[t[:, None] + np.arange(-31, -15)], dtype=np.float64).mean(1)
    jump = np.abs(np.asarray(x[t], float) - x[t - 1])
    dev = np.abs(x[t] - pre)
    return np.log1p(
        np.column_stack(
            [
                np.quantile(jump, 0.9, axis=1),
                jump.max(1),
                np.quantile(dev, 0.9, axis=1),
                dev.max(1),
            ]
        )
    )


def split(v, anchor, case, ctl):
    """Exact symmetric secant of RMS applied to a difference between two observations."""
    f = np.asarray(v, float).mean(1)
    a = np.asarray(anchor, float).mean(1)
    norm = np.sqrt(np.mean(f * f, axis=1))
    den = f.shape[1] * (norm[case] + norm[ctl])
    slope = (f[case] + f[ctl]) / np.where(den[:, None] > 0, den[:, None], 1.0)

    def lin(x):
        return (slope * x).sum(1)

    d0 = lin(a[case] - a[ctl])
    case_shift = lin((f - a)[case])
    ctl_shift = lin((f - a)[ctl])
    peer = case_shift - ctl_shift
    gap = norm[case] - norm[ctl]
    close(d0 + peer, gap, 1.0e-10)
    return np.column_stack([gap, d0, peer, case_shift, ctl_shift])


@torch.no_grad()
def run(i, n):
    from ..data import gather

    rows = []
    for task in tasks()[i::n]:
        x = signal(task)
        with np.load(LAYER / f"{task}.npz") as z:
            ends = z["ends"]
            v = z["views"][..., 0]
        computed = [parts(gather(x, ends[a : a + BS])) for a in range(0, len(ends), BS)]
        check, anchor = (np.concatenate(p) for p in zip(*computed))
        error = close(check, v, 2e-5)
        sha = archive(LAYER / f"anchor_{task}.npz", anchor=anchor, ends=ends)
        lo, hi, panels = axis(task)
        extras = np.concatenate(
            [
                diagnostics(x, np.arange(a, min(a + 1024, hi)))
                for a in range(lo, hi, 1024)
            ]
        )
        for panel in panels:
            with np.load(PLAN / f"{task}_{panel}.npz") as z:
                plan = dict(z)
            z = extras[plan["clean"] - lo]
            scale = np.maximum(
                (np.quantile(z, 0.90, axis=0) - np.quantile(z, 0.10, axis=0)) / 2.563,
                0.05,
            )
            for width in WIDTHS:
                ok = plan["dist"] <= width
                if not ok.any():
                    continue
                ev = plan["event"][ok]
                t = plan["case"][ok]
                b = plan["ctl"][ok]
                base = split(
                    v, anchor, np.searchsorted(ends, t), np.searchsorted(ends, b)
                )
                remaining = (extras[t - lo] - extras[b - lo]) / scale
                values = np.column_stack([base, remaining])
                ma = mean_event(values, ev).mean(0)
                draws, tiny = exp_draw(values, b // BLOCK, (task, panel, width), ev)
                archive(
                    OUT / "anchors" / f"{task}_{panel}_{width}.npz",
                    point=ma,
                    draws=draws,
                    tiny=tiny,
                )
                names = [
                    "end_gap",
                    "anchor_term",
                    "peer_term",
                    "case_shift",
                    "normal_shift",
                    "jump90_balance",
                    "jump_max_balance",
                    "deviation90_balance",
                    "deviation_max_balance",
                ]
                for j, term in enumerate(names):
                    lower, upper = intervals(draws[:, j]) if not tiny else (None, None)
                    rows.append(
                        dict(
                            task=task,
                            domain="PSM" if task == "PSM" else "SMD",
                            panel=panel,
                            width=width,
                            term=term,
                            value=ma[j],
                            lo=lower,
                            hi=upper,
                            sparse=tiny,
                            error=error,
                            anchor_sha=sha,
                        )
                    )
        print(task, error, flush=True)
    table(f"endpoint_{i}", rows, OUT / "shards")


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
