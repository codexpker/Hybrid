"""Frozen controlled panels. Every paired draw retains masks, cells, directions and training repeats."""

from collections import defaultdict
import sys
import numpy as np
import pandas as pd

from ..conditional_validity import common as cv
from ..conditional_validity.statistics import auc, counts
from ..conditional_validity.rank_uncertainty import scores
from ..model import evaluation_masks
from .common import BANK, OLD, OUT, SHARD, MAIN, COMPARISONS, regions, table
from .extract import split, saved
from .banks import STAGES


def design(name):
    timing = name.startswith("timing")
    if timing:
        cells = ("EE", "LL", "EL", "LE")
        contrasts = [
            ("paired", [2, 3], [0, 1]),
            ("EL-EE", [2], [0]),
            ("LE-LL", [3], [1]),
        ]
    else:
        cells = ("normal", "+", "-")
        contrasts = [("paired", [1, 2], [0]), ("+", [1], [0]), ("-", [2], [0])]
    cohort = "confirm" if name in ("timing3", "weak_new") else "existing"
    return cells, contrasts, cohort, "timing" if timing else "weak"


def visible(order, lag):
    receiver, sender = order[:, 4], order[:, 0]
    masks = evaluation_masks(8).numpy()
    return (masks[:, receiver, -1] != masks[:, sender, (191 - lag) // 16]).sum(0)


def sign_values(u):
    """Final axis [coordinate] retained. Keep negative evidence out of the RMS."""
    weighted = u["delta"] * u["rho2"]
    return dict(
        delta=u["delta"],
        positive=u["positive"],
        signed=weighted,
        new=u["new"],
        old=u["old"],
        reference=u["reference"],
    )


def summary(key, x):
    r = regions(np.asarray(x).reshape(-1, 4))
    return [
        dict(
            **key,
            component=name,
            n_values=x.size // 4,
            **{k: a[i] for k, a in r.items()},
        )
        for i, name in enumerate(cv.COMP)
    ]


def local_components(name, key, cells, order, rows):
    k = key["stratum"]
    packed, u = saved(f"{name}_{k}")
    z = packed.reshape(len(cells), len(order), 5, 8, -1)
    x = z[:, np.arange(len(order)), :, order[:, 4], :].transpose(1, 0, 2, 3)
    assert x.shape == (len(cells), len(order), 5, 21)
    views = sign_values(split(x))
    levels = dict(
        view=views,
        local={c: v.mean(2) for c, v in views.items()},
        system={
            c: u[:, j].reshape(len(cells), len(order), 4)
            for j, c in enumerate(("old", "new"))
        },
    )
    for level, items in levels.items():
        for c, x in items.items():
            for i, cell in enumerate(cells):
                rows["synthetic_values"].extend(
                    summary(dict(**key, stage=level, field=c, cell=cell), x[i])
                )
    return levels


def signal_gap(positive, negative, stage):
    # A separate AUC per view, then an equal mean of five statistics.
    if stage != "view":
        positive = positive[:, :, None]
        negative = negative[:, :, None]
    for i, c in enumerate(cv.COMP):
        p = positive[..., i]
        n = negative[..., i]
        dif = p.mean(0) - n.mean(0)
        yield dict(
            component=c,
            case=p.mean(dtype=float),
            control=n.mean(dtype=float),
            gap=dif.mean(dtype=float),
            win=cv.win(dif).mean(),
            auc=np.mean([auc(a, b) for a, b in zip(p.T, n.T)]),
        )


def scored(batch, k):
    d = {}
    for seed in cv.SEEDS:
        f = BANK / f"syn_{seed}_{batch}_{k}.npz"
        with np.load(f) as z:
            d[seed] = dict(z)
    return d


def run(k, _):
    from ..guided_metrics import compare

    assert (OUT / "sealed.json").exists()
    rows = defaultdict(list)
    synthetic = pd.read_csv(OUT / "tables" / "backgrounds.csv")
    cal = {s: cv.read(OUT / "config" / f"synthetic_{s}.json") for s in cv.SEEDS}
    legacy = pd.concat(pd.read_csv(OLD / "mechanism" / f"syn{s}.csv") for s in cv.SEEDS)
    for r in synthetic[
        (synthetic.stratum == k) & (synthetic.batch != "cal")
    ].itertuples():
        batch = r.batch
        cells, directions, cohort, kind = design(batch)
        key = dict(
            cohort=cohort, task=kind, batch=batch, stratum=k, lag=r.lag, noise=r.noise
        )
        with np.load(OUT / "inputs" / f"{batch}_{k}.npz") as f:
            order = f["order"]
        available = visible(order, r.lag)
        if cohort == "existing":
            with np.load(cv.LAYER / f"synthetic{k}.npz") as f:
                np.testing.assert_array_equal(available, f[batch + "_visible"].sum(1))
        data = scored(batch, k)
        levels = local_components(batch, key, cells, order, rows)
        for direction, ip, ic in directions:
            for group, valid in (
                ("all", available >= 0),
                ("0-2", available < 3),
                ("3-5", available >= 3),
            ):
                if not valid.any():
                    continue
                item = dict(
                    **key, direction=direction, visibility=group, n=int(valid.sum())
                )
                for stage, d in levels.items():
                    for tag, x in d.items():
                        results = signal_gap(x[ip][:, valid], x[ic][:, valid], stage)
                        rows["synthetic_channels"].extend(
                            dict(**item, stage=stage, field=tag, **v) for v in results
                        )
                for seed, dd in data.items():
                    for h, level in enumerate(STAGES):
                        t = dd["Time"][:, valid, h]
                        v0 = cv.win(t[ip].mean(0) - t[ic].mean(0))
                        for method, x in dd.items():
                            v = x[:, valid, h]
                            p, n = v[ip], v[ic]
                            res = compare(n.ravel(), p.ravel(), cal[seed][method][h])
                            mom = cv.win(p.mean(0) - n.mean(0))
                            rows["controlled"].append(
                                dict(
                                    **item,
                                    seed=seed,
                                    level=level,
                                    method=method,
                                    **res,
                                    win=mom.mean(),
                                    repair=(mom - v0).clip(min=0).mean(),
                                    loss=(v0 - mom).clip(min=0).mean(),
                                )
                            )
                if group == "all":
                    # Draw backgrounds once per batch ID, identically across timing conditions.
                    tag = (
                        kind,
                        int(batch[-1])
                        if kind == "timing"
                        else (k if cohort == "existing" else ("new", k)),
                    )
                    n = len(available)
                    draw = [np.ones((1, n)), *counts(tag, n)]
                    vals = []
                    for method in MAIN:
                        arrays = []
                        for dd in data.values():
                            v = dd[method][..., 1]
                            arr = scores(v[ip].T, v[ic].T, draw)
                            cv.close(auc(v[ip], v[ic]), arr[0], 1e-10)
                            arrays.append(arr)
                        vals.append(np.mean(arrays, axis=0))
                    cv.archive(
                        OUT / "intervals" / f"{batch}_{k}_{direction}.npz",
                        auc=np.stack(vals, axis=1),
                    )
        print(batch, k, flush=True)
    frame = pd.DataFrame(rows["controlled"])
    q = frame.query(
        "cohort=='existing' and visibility=='all' and method in ['Time','Uniform','E-S']"
    ).copy()
    q["bank"] = q.batch.apply(
        lambda tag: int(tag[-1]) if tag.startswith("timing") else -1
    )
    q["experiment"] = q.task + q.direction.where(q.direction.isin(["+", "-"]), "")
    q = q[~q.direction.isin(["EL-EE", "LE-LL"])]
    j = q.merge(
        legacy,
        on=["bank", "experiment", "noise", "lag", "level", "seed", "method"],
        validate="one_to_one",
    )
    assert len(j) == 6 * 3 * 3 * 2
    for m in ("auc", "ap", "tpr5", "fpr", "tpr", "net"):
        cv.close(j[m + "_x"], j[m + "_y"], 1e-9)
    for label, records in rows.items():
        table(f"{label}_{k}", records, SHARD / "controlled")


def report():
    def fetch(name):
        return pd.concat(
            pd.read_csv(SHARD / "controlled" / f"{name}_{i}.csv") for i in range(6)
        )

    q = table("controlled", fetch("controlled"))
    a = table("synthetic_channels", fetch("synthetic_channels"))
    v = table("synthetic_values", fetch("synthetic_values"))
    by = ["cohort", "task"]
    main = by + ["direction", "level", "method"]
    m = ["auc", "ap", "fpr", "tpr", "net", "tpr5", "gap", "win", "repair", "loss"]
    primary = q[q.visibility == "all"]
    z = table(
        "controlled_seed", primary.groupby(main + ["seed"], as_index=False)[m].mean()
    )
    table("controlled_summary", z.groupby(main, as_index=False)[m].mean())
    for tag in ["lag", "noise", "visibility"]:
        t = q if tag == "visibility" else primary
        table("controlled_" + tag, t.groupby(main + [tag], as_index=False)[m].mean())
    table(
        "component_summary",
        a[a.visibility == "all"]
        .groupby(by + ["direction", "stage", "field", "component"], as_index=False)[
            ["case", "control", "gap", "win", "auc"]
        ]
        .mean(),
    )
    table(
        "sign_summary",
        v.groupby(by + ["cell", "stage", "field", "component"], as_index=False)[
            ["mean", "neg", "zero", "pos", "positive", "negative", "p95", "p99"]
        ].mean(),
    )
    intervals = []
    per = []
    for (cohort, task, direction), group in primary.groupby(by + ["direction"]):
        subset = group[group.level == "system"]
        m = group["n"].groupby(group["batch"]).first()
        keys = dict(cohort=cohort, task=task, direction=direction)
        vals = []
        for b in sorted(group.batch.unique()):
            for k in range(6):
                with np.load(OUT / "intervals" / f"{b}_{k}_{direction}.npz") as f:
                    vals.append(f["auc"])
        data = np.mean(vals, 0)
        d = dict(zip(MAIN, data.T))
        ms = subset.pivot_table(index="seed", columns="method", values="auc")
        for method in MAIN:
            cv.close(d[method][0], ms[method].mean(), 1e-10)
        for target, ref in [(name, None) for name in MAIN] + list(COMPARISONS):
            tag = target if ref is None else target + "-" + ref
            x = d[target] if ref is None else d[target] - d[ref]
            y = ms[target] if ref is None else ms[target] - ms[ref]
            lo, hi = np.quantile(x[1:], [0.025, 0.975])
            intervals.append(
                dict(
                    **keys,
                    method=tag,
                    backgrounds=int(m.sum() * (6 if task == "weak" else 1)),
                    auc=x[0],
                    lo=lo,
                    hi=hi,
                    sd=y.std(),
                    minimum=y.min(),
                    maximum=y.max(),
                )
            )
            for s, val in y.items():
                per.append(dict(**keys, seed=s, method=tag, auc=val))
    table("controlled_intervals", intervals)
    table("controlled_paired", per)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        run(*map(int, sys.argv[1:]))
