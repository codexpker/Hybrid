"""Audit the loss of negative contrasts on already paired views.

All linear terms use the old symmetric RMS secant. Its two side contributions
are projections, usually different from the separate RMS values. Only the
difference must agree. No negative observation is ever assigned a system score.
"""

from collections import defaultdict

import numpy as np
import pandas as pd

from ..conditional_validity import common as cv
from ..conditional_validity.statistics import exp_draw
from .common import PUB, domain, plans, table
from .matched import take_matched


def terms(values, pos, neg):
    # Per pair, receiver and coordinate. Chunking only controls temporary memory.
    f = values["old"].mean(1, dtype=np.float64)
    mag = np.sqrt((f * f).mean(1))
    a, b = f[pos], f[neg]
    den = f.shape[1] * (mag[pos] + mag[neg])
    h = (a + b) / np.where(den > 0, den, 1)[:, None, :]

    def both(x, y):
        # Apply the same h to the two sides, averaging only the view axis first.
        return np.stack([(h * p.mean(1, dtype=float)).sum(1) for p in (x, y)], 1)

    pool = {}
    for name in ("old", "reference", "new", "signed"):
        pool[name] = both(values[name][pos], values[name][neg])
    x, y = values["signed"][pos], values["signed"][neg]
    loss = pool["signed"] - pool["new"]
    pool["discarded"] = loss
    for name, mask in [
        ("both_negative", (x < 0) & (y < 0)),
        ("both_nonpositive", (x <= 0) & (y <= 0)),
    ]:
        pool[name] = both(x * mask, y * mask)
    pool["one_zero_other_negative"] = pool["both_nonpositive"] - pool["both_negative"]
    pool["other_positive"] = loss - pool["both_nonpositive"]
    # Ties at zero are included but contribute zero. Positive-only cases carry no negative term.
    cv.close(pool["old"], pool["reference"] + pool["signed"], 2e-5)
    cv.close(pool["old"][:, 0] - pool["old"][:, 1], mag[pos] - mag[neg], 1e-10)
    assert (pool["discarded"] <= 1e-9).all()
    return np.stack(list(pool.values()), 1), list(pool)


def calc():
    results = defaultdict(list)
    units = []

    def export(tag, v):
        for i, term in enumerate(names):
            for j, coord in enumerate(cv.COMP):
                p, n = v[0, i, :, j]
                dif = v[1:, i, 0, j] - v[1:, i, 1, j]
                ci = (
                    np.quantile(dif, [0.025, 0.975])
                    if tag["fixed"] != tag["devices"]
                    else (None, None)
                )
                yield dict(
                    **tag,
                    term=term,
                    component=coord,
                    case=p,
                    control=n,
                    gap=p - n,
                    lo=ci[0],
                    hi=ci[1],
                )

    for task in cv.tasks():
        ends, v = take_matched(task)
        for panel in ("public", "query"):
            for width in cv.WIDTHS:
                plan = plans(task, panel)
                ok = plan["dist"] <= width
                if not ok.any():
                    continue
                p, q, ev = [plan[k][ok] for k in ("case", "ctl", "event")]
                i, j = np.searchsorted(ends, p), np.searchsorted(ends, q)
                assert np.array_equal(ends[i], p) and np.array_equal(ends[j], q)
                chunks = []
                for start in range(0, len(p), 1024):
                    z, names = terms(
                        v, i[start : start + 1024], j[start : start + 1024]
                    )
                    chunks.append(z)
                data = np.concatenate(chunks)
                x = data.reshape(len(p), -1)
                d, fix = exp_draw(x, q // cv.BLOCK, (task, panel, width), ev)
                r = np.vstack([cv.mean_event(x, ev).mean(0), d]).reshape(
                    -1, *data.shape[1:]
                )
                key = dict(domain=domain(task), panel=panel, width=width)
                units.extend(
                    export(dict(**key, task=task, devices=1, fixed=int(fix)), r)
                )
                results[(domain(task), panel, width)].append((r, fix))
        del v
    rows = []
    for (dom, panel, w), items in results.items():
        key = dict(
            domain=dom,
            panel=panel,
            width=w,
            devices=len(items),
            fixed=sum(int(x[1]) for x in items),
        )
        rows.extend(export(key, np.mean([v for v, f in items], axis=0)))
    out = pd.DataFrame(rows)
    prev = pd.read_csv(PUB / "matched_intervals.csv")
    for name, col in [
        ("signed", "signed_gap"),
        ("reference", "anchor"),
        ("old", "old_gap"),
        ("new", "positive_gap"),
        ("discarded", "negative_gap"),
    ]:
        f = out[out.term == name].copy()
        f["term"] = col + "_" + f.component
        merged = prev.merge(
            f,
            on=["domain", "panel", "width", "term", "fixed", "devices"],
            validate="one_to_one",
        )
        assert len(merged) == 32
        for old, new in [("mean", "gap"), ("lo_x", "lo_y"), ("hi_x", "hi_y")]:
            cv.close(merged[old], merged[new], 1e-9)
    table("secant", rows)
    table("secant_devices", units)
    print("Verified exact projection on both sides and all 160 old contrast estimates.")


if __name__ == "__main__":
    calc()
