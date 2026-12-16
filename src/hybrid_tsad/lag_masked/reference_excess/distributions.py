"""Measure zero masses and both tails without throwing away large coordinated normal changes."""

import sys

import numpy as np
import pandas as pd

from ..conditional_validity import common as cv
from .common import OUT, SHARD, subjects, domain, table
from .real import input_axis, clean_and_large
from .extract import saved, split


def quant(a):
    q = np.quantile(a, [0.05, 0.5, 0.95, 0.99], overwrite_input=True)
    return dict(p05=q[0], median=q[1], p95=q[2], p99=q[3])


def metrics(vector):
    x = np.asarray(vector).ravel()
    m = x.mean(dtype=float)
    neg = x[x < 0].sum(dtype=float) / len(x)
    minus = float((x < 0).mean())
    plus = float((x > 0).mean())
    stats = dict(
        n_values=len(x),
        mean=m,
        negative=neg,
        positive=m - neg,
        neg=minus,
        pos=plus,
        zero=float((x == 0).mean()),
    )
    # Only a copy is partitioned. Banks and unaggregated rows remain immutable.
    return {**stats, **quant(x.copy())}


def panels(sections, locations, meta, rows):
    # Compute exact pooled tails coordinate by coordinate to bound peak RAM.
    for h, component in enumerate(cv.COMP):
        for name in ("old", "delta", "positive", "signed", "new", "reference"):

            def index(part):
                x = split(part)
                if name == "signed":
                    return x["delta"][..., h] * x["rho2"][..., 0]
                return x[name][..., h]

            v = np.concatenate([index(s) for s, _ in sections])
            f = v.mean(1)
            d = {"view": v, "channel": f}
            if name in ("old", "new"):
                u = np.concatenate([t[:, int(name == "new"), h] for _, t in sections])
                cv.close((f**2).mean(1) ** 0.5, u, 2e-5)
                d["system"] = u
            for panel, groups in locations.items():
                for group, idx in groups.items():
                    if not len(idx):
                        continue
                    for level, t in d.items():
                        item = metrics(t[idx])
                        rows.append(
                            dict(
                                **meta,
                                panel=panel,
                                group=group,
                                component=component,
                                field=name,
                                stage=level,
                                n=len(idx),
                                **item,
                            )
                        )
            del v, f, d


def run(i, n):
    assert (OUT / "sealed.json").exists()
    jobs = sorted(subjects(), key=lambda k: -(cv.axis(k)[1] - cv.axis(k)[0]))
    rows = []
    for task in jobs[i::n]:
        file, signal, y, valid = input_axis(task)
        if not valid:
            continue
        t = cv.axis(task)[0]
        locations = {}
        for panel in ("public", "query") if task in cv.tasks() else ("public",):
            a, b = cv.axis(task)[2][panel]
            clean, large, _ = clean_and_large(signal, y, a, b)
            locations[panel] = dict(
                clean=clean + a - t,
                positive=np.flatnonzero(y[a:b]) + a - t,
                large=large + a - t,
            )
        sections = [saved(r["file"]) for r in cv.entries(task)]
        panels(
            sections,
            locations,
            dict(task=task, file=file, domain=domain(task), seed=0),
            rows,
        )
        del sections
        print(task, flush=True)
    for name in sorted(["hai"] + [f"fit{s}_{j}" for s in cv.SEEDS for j in (0, 1)])[
        i::n
    ]:
        sections = [saved(name)]
        loc = "holdout" if name == "hai" else "fit"
        domain_s = "TEP" if name.endswith("_0") else "HAI"
        panels(
            sections,
            {loc: dict(clean=np.arange(len(sections[0][0])))},
            dict(
                task=name,
                file=domain_s,
                domain=domain_s,
                seed=0 if name == "hai" else int(name[3:7]),
            ),
            rows,
        )
        print(name, flush=True)
    table(f"values_{i}", rows, SHARD / "distributions")


def report():
    d = table(
        "real_values",
        pd.concat(
            [
                pd.read_csv(f)
                for f in sorted((SHARD / "distributions").glob("values_*.csv"))
            ]
        ),
    )
    by = ["domain", "panel", "group", "component", "field", "stage"]
    v = [
        "mean",
        "neg",
        "zero",
        "pos",
        "negative",
        "positive",
        "p05",
        "median",
        "p95",
        "p99",
    ]
    a = d.groupby(by + ["file"], as_index=False)[v].mean()
    b = a.groupby(by, as_index=False)[v].mean()
    b["files"] = a.groupby(by).size().values
    table("distribution", b)
    assert np.allclose(d.pos + d.neg + d.zero, 1)
    assert np.allclose(d["mean"], d.negative + d.positive, atol=1e-7)
    assert (d[d.field.isin(["new", "positive", "old"])].neg == 0).all()
    print(len(d), len(b))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        run(*map(int, sys.argv[1:]))
