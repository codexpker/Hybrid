"""Why does a negative difference disappear? Descriptive follow-up on fixed pairs.

Re-capture only missing endpoint-support and clip flags on previously matched
windows. This does not change any bank, caliper, model, threshold or rank.
"""

import time
import numpy as np
import pandas as pd
import torch

from ..conditional_validity import common as cv
from ..conditional_validity.statistics import exp_draw
from ..relation_evidence import BS
from .score import feature
from .common import PUB, OUT, plans, domain, table
from .matched import take_matched
from .extract import locked

LABELS = ("nonzero", "rho_zero", "invisible", "clip_ceiling", "visible_tie")


def classify(delta, rho2, support, at_ceiling):
    """Mutually exclusive zero causes. A capped tie includes either sign."""
    hit = delta == 0
    state = np.where(rho2 == 0, 1, np.where(~support, 2, np.where(at_ceiling, 3, 4)))
    return np.where(hit, state, 0).astype(np.uint8)


@torch.inference_mode()
def collect(task, ends, v):
    from ..data import gather

    x = cv.signal(task)
    path = OUT / "flags" / (task + ".npz")
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["ends"], ends)
            return f["flags"], cv.digest(path)
    items = []
    for a in range(0, len(ends), BS):
        sl = slice(a, a + BS)
        xb = gather(x, ends[sl])
        trace = {}
        feature(xb, trace)
        delta = trace["delta"][..., 0].cpu().numpy()
        for name in ("signed", "old", "reference", "new"):
            actual = trace["delta"] * trace["rho2"] if name == "signed" else trace[name]
            cv.close(actual[..., 0].cpu(), v[name][sl, ..., 0], 2e-5)
        ref = (xb[:, -1, None, :] - trace["mu"]) / trace["sd"]
        items.append(
            classify(
                delta,
                trace["rho2"][..., 0].cpu().numpy(),
                trace["support"][..., -1].cpu().numpy(),
                (ref.abs() >= 8).cpu().numpy(),
            )
        )
    flags = np.concatenate(items)
    np.testing.assert_array_equal(flags != 0, v["signed"][..., 0] == 0)
    return flags, cv.archive(path, ends=ends, flags=flags)


def partition(f, signed, flags, i, j):
    # Original conditional_validity endpoint secant for these exact pairs.
    mag = np.sqrt((f * f).mean(1))
    den = f.shape[1] * (mag[i] + mag[j])
    h = (f[i] + f[j]) / np.where(den > 0, den, 1)[:, None]
    x, y = signed[i], signed[j]
    a, b = flags[i], flags[j]
    out = []
    for k in range(1, len(LABELS)):
        is_case_negative = (x < 0) & (b == k)
        is_control_negative = (y < 0) & (a == k)
        parts = []
        for mask, s in [(is_case_negative, x), (is_control_negative, y)]:
            parts.append(mask.mean((1, 2)))
            parts.append((h * (s * mask).mean(1, dtype=float)).sum(1))
        out.append(np.stack(parts, 1))
    return np.stack(out, 1)


def run():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    locked()
    assert (OUT / "sealed.json").is_file()
    idx = []
    unit = []
    groups = {}

    def records(key, v):
        for k, kind in enumerate(LABELS[1:]):
            ca, x, co, y = v[0, k]
            dif = v[1:, k, 1] - v[1:, k, 3]
            lo, hi = (
                (None, None)
                if key["devices"] == key["fixed"]
                else np.quantile(dif, [0.025, 0.975])
            )
            yield dict(
                **key,
                zero_side=kind,
                case_neg_control_zero=ca,
                case_zero_control_neg=co,
                case=x,
                control=y,
                gap=x - y,
                lo=lo,
                hi=hi,
            )

    for task in cv.tasks():
        t = time.perf_counter()
        ends, v = take_matched(task)
        flags, sha = collect(task, ends, v)
        signed = v["signed"][..., 0]
        np.testing.assert_array_equal(flags != 0, signed == 0)
        idx.append(
            dict(task=task, n=len(ends), sha=sha, seconds=time.perf_counter() - t)
        )
        f = v["old"][..., 0].mean(1, dtype=float)
        for panel in ("public", "query"):
            for w in cv.WIDTHS:
                pl = plans(task, panel)
                ok = pl["dist"] <= w
                if not ok.any():
                    continue
                pts, ctl, ev = [pl[n][ok] for n in ("case", "ctl", "event")]
                i, j = np.searchsorted(ends, pts), np.searchsorted(ends, ctl)
                np.testing.assert_array_equal(ends[i], pts)
                np.testing.assert_array_equal(ends[j], ctl)
                values = np.concatenate(
                    [
                        partition(f, signed, flags, i[q : q + 2048], j[q : q + 2048])
                        for q in range(0, len(i), 2048)
                    ]
                )
                xx = values.reshape(len(i), -1)
                dd, fixed = exp_draw(xx, ctl // cv.BLOCK, (task, panel, w), ev)
                r = np.vstack([cv.mean_event(xx, ev).mean(0), dd]).reshape(-1, 4, 4)
                key = dict(domain=domain(task), panel=panel, width=w)
                unit.extend(
                    records(dict(**key, task=task, devices=1, fixed=int(fixed)), r)
                )
                groups.setdefault((domain(task), panel, w), []).append((r, fixed))
        del v
    rows = []
    for (dom, panel, w), group in groups.items():
        key = dict(
            domain=dom,
            panel=panel,
            width=w,
            devices=len(group),
            fixed=sum(int(z[1]) for z in group),
        )
        rows.extend(records(key, np.mean([z for z, fixed in group], axis=0)))
    for name, data, sec, x in [
        ("zero_sources", rows, "secant", []),
        ("zero_devices", unit, "secant_devices", ["task"]),
    ]:
        a = pd.read_csv(PUB / (sec + ".csv")).query(
            "term=='one_zero_other_negative' and component=='end'"
        )
        cols = ["domain", "panel", "width"] + x
        keep = ["case", "control", "gap"]
        check = pd.DataFrame(data).groupby(cols)[keep].sum()
        cv.close(a.set_index(cols)[keep].sort_index(), check, 1e-9)
        table(name, data)
    table("zero_flags", idx)
    print(
        sum(r["n"] for r in idx),
        "fixed positions. All zero-source terms reproduce both sides of the endpoint contrast.",
    )


if __name__ == "__main__":
    run()
