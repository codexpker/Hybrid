"""Offline factorial accounting. Each step retains the original block pairing."""

from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .gate import auc, directions
from .tables import ARMS, PAIR
from ..balanced_interaction.design import DOC

META = ["kind", "seed", "arm", "lag", "noise", "bank"]
CELL = ["EE", "LL", "EL", "LE"]
FIELDS = (
    "truth prediction residual abs cosine score system_abs system_cosine system".split()
)
GAPS = ["D", "Br", "As", "gEL", "gLE", "hEL", "hLE"]
REGIMES = ["unavailable", "partial", "visible"]
BOOT = 1000


def effects(s):
    ee, ll, el, le = s.astype(float)
    d = (el + le - ee - ll) / 2
    b = (el + ll - ee - le) / 2
    a = (le + ll - ee - el) / 2
    result = dict(D=d, Br=b, As=a, gEL=el - ee, gLE=le - ll, hEL=el - ll, hLE=le - ee)
    np.testing.assert_allclose(
        [d + b, d - b, d - a, d + a],
        [result[k] for k in GAPS[3:]],
        rtol=1e-12,
        atol=1e-12,
    )
    return result


def detail(s):
    g = effects(s)
    return dict(
        **directions(s),
        D_positive=(g["D"] > 0).mean(),
        both_g=((g["gEL"] > 0) & (g["gLE"] > 0)).mean(),
        both_h=((g["hEL"] > 0) & (g["hLE"] > 0)).mean(),
        **{k + "_mean": v.mean() for k, v in g.items()},
    )


def summarize(s, timing):
    n, s1 = s
    labels = np.r_[np.zeros(n.size), np.ones(s1.size)]
    weights = np.r_[np.ones(n.size), np.full(s1.size, n.size / s1.size)]
    return dict(
        auc=auc(n, s1),
        ap=average_precision_score(
            labels, np.r_[n.ravel(), s1.ravel()], sample_weight=weights
        ),
        normal=n.mean(),
        edited=s1.mean(),
        gap=s1.mean() - n.mean(),
    )


def named(a, task):
    if task == "timing":
        e, late, b, c = a
        return dict(
            both=(a[:2], a[2:]), gEL=(e, b), gLE=(late, c), hEL=(late, b), hLE=(e, c)
        )
    if task == "platform":
        return dict(legal=(a[0], a[1]), violation=(a[1], a[2]))
    return dict(both=(a[:1], a[1:]), positive=(a[0], a[1]), negative=(a[0], a[2]))


def summary_values(rows, by):
    return pd.DataFrame(rows).groupby(by, as_index=False).mean(numeric_only=True)


def moment(v):
    n, sx, sy, xx, xy, sse = v
    return dict(
        n=n, rmse=np.sqrt(sse / n), slope=(xy - sx * sy / n) / (xx - sx * sx / n)
    )


def annotate(x, ids):
    return x.assign(**ids)[[*ids, *x.columns]]


def write(frame, root, name):
    if isinstance(frame, list):
        frame = pd.DataFrame(frame)
    frame.to_csv(root / (name + ".csv"), index=False, lineterminator="\n")


def collect(work, root):
    records = []
    metrics = []
    history = []
    normal = []
    fields = []
    views = []
    vis = []
    for kind, seed in [("real", i) for i in (2025, 2026, 2027)] + [("syn", 2025)]:
        tag = f"{kind}{seed}"
        traces = []
        for trained in (False, True):
            folder = (work / "trained" if trained else work) / tag
            for i in pd.read_csv(folder / "complete.csv").itertuples():
                path = folder / f"{i.k}.npz"
                assert hashlib.sha256(path.read_bytes()).hexdigest() == i.sha256
                with np.load(path) as f:
                    assert list(f["fields"]) == FIELDS
                    for mode in (0, 1):
                        arm = ARMS[2 * int(trained) + mode]
                        src = dict(
                            kind=kind, seed=seed, arm=arm, lag=i.lag, noise=i.noise
                        )
                        for side, (offset, end) in enumerate(
                            ((0, "aligned"), (2, "endpoint"))
                        ):
                            for group, v in zip(
                                ("visible", "hidden", "all"),
                                [
                                    *f[f"mom{mode}"][offset : offset + 2],
                                    f[f"mom{mode}"][offset : offset + 2].sum(0),
                                ],
                            ):
                                normal.append(
                                    dict(**src, position=end, prior=group, **moment(v))
                                )
                        for name in (
                            "time0",
                            "time1",
                            "time2",
                            "weak",
                            "strong",
                            "platform",
                        ):
                            if name == "platform" and i.k >= 2:
                                continue
                            timing = name.startswith("time")
                            task = "timing" if timing else name
                            bank = (
                                int(name[-1])
                                if timing
                                else (i.k if task == "platform" else 0)
                            )
                            meta = dict(**src, bank=bank)
                            if task == "platform":
                                meta.update(lag=8, noise=0.1)
                            val = f[f"{name}{mode}"]
                            flags = f[name + "_support"]
                            endpoints = flags[:, :, -1]
                            counts = endpoints.sum(1)
                            supported = flags.any(-1)
                            if task == "weak":
                                vis.append(
                                    dict(
                                        **src,
                                        endpoint=endpoints.mean(),
                                        legal=supported.mean(),
                                        prior_hidden_partial=(
                                            supported & ~endpoints
                                        ).sum()
                                        / (~endpoints).sum(),
                                        others=flags[:, :, :-1]
                                        .sum(-1)[~endpoints]
                                        .mean(),
                                    )
                                )
                            base = arm == "Normal" and task != "platform"
                            for level, col in (("system", 8), ("local", 5)):
                                score = val[..., col].mean(-1)
                                if base:
                                    ref = f[name + "_" + level]
                                    np.testing.assert_allclose(ref, score, atol=4e-6)
                                    score = ref
                                for direction, z in named(score, task).items():
                                    metrics.append(
                                        dict(
                                            **meta,
                                            level=level,
                                            task=task,
                                            direction=direction,
                                            **summarize(z, timing),
                                        )
                                    )
                                if not timing:
                                    continue
                                if base:
                                    for old in (
                                        ["Normal", "Interaction", "Base"]
                                        if kind == "syn"
                                        else ["Normal", "Interaction"]
                                    ):
                                        p = (
                                            work
                                            / "archive"
                                            / f"{tag}_{old}_{i.lag}_{i.noise}.npz"
                                        )
                                        with np.load(p) as a:
                                            v = a[name + "_" + level]
                                        if old == "Normal":
                                            np.testing.assert_array_equal(v, score)
                                            continue
                                        oid = dict(meta, arm=old, level=level)
                                        records.append(
                                            annotate(
                                                pd.DataFrame(
                                                    dict(
                                                        id=np.arange(len(v.T)),
                                                        visible_views=counts,
                                                        **dict(zip(CELL, v)),
                                                        **effects(v),
                                                    )
                                                ),
                                                oid,
                                            )
                                        )
                                        history.append(dict(**oid, **detail(v)))
                                ids = dict(**meta, level=level)
                                records.append(
                                    annotate(
                                        pd.DataFrame(
                                            dict(
                                                id=np.arange(len(score.T)),
                                                visible_views=counts,
                                                **dict(zip(CELL, score)),
                                                **effects(score),
                                            )
                                        ),
                                        ids,
                                    )
                                )
                                history.append(dict(**ids, **detail(score)))
                                for v in range(5):
                                    views.append(
                                        dict(**ids, view=v, **detail(val[:, :, v, col]))
                                    )
                                views.append(dict(**ids, view=5, **detail(score)))
                                for group, keep in [
                                    ("0-2", counts <= 2),
                                    ("3-5", counts >= 3),
                                ]:
                                    views.append(
                                        dict(
                                            **ids,
                                            view=6 if group == "0-2" else 7,
                                            n=keep.sum(),
                                            **detail(score[:, keep]),
                                        )
                                    )
                            if not timing:
                                continue
                            # Record each pulse's support before the intervention for pairing.
                            # Open support is always 16 (all aligned samples inside window).
                            perm = f[name + "_order"]
                            bg, v = np.indices(endpoints.shape)
                            group = np.where(endpoints, 2, supported.astype(int))
                            tr = dict(
                                id=bg.ravel(),
                                view=v.ravel(),
                                sender=perm[bg, 0].ravel(),
                                receiver=perm[bg, 4].ravel(),
                                original_end=endpoints.ravel().astype(int),
                                original_other=flags[:, :, :-1].sum(-1).ravel(),
                                actual_end=(endpoints | bool(mode)).ravel().astype(int),
                                actual_legal=(supported | bool(mode))
                                .ravel()
                                .astype(int),
                            )
                            for k, field in enumerate(FIELDS):
                                a = val[..., k]
                                for j, c in enumerate(CELL):
                                    tr[c + "_" + field] = a[j].ravel()
                                for group_id, label in enumerate(REGIMES + ["all"]):
                                    keep = (
                                        group == group_id
                                        if group_id < 3
                                        else np.ones_like(group, bool)
                                    )
                                    if keep.any():
                                        data = a[:, keep].astype(float)
                                        fields.append(
                                            dict(
                                                **meta,
                                                group=label,
                                                field=field,
                                                n=keep.sum(),
                                                **dict(zip(CELL, data.mean(1))),
                                                **{
                                                    key: q.mean()
                                                    for key, q in effects(data).items()
                                                },
                                            )
                                        )
                            traces.append(annotate(pd.DataFrame(tr), meta))
        pd.concat(traces).to_csv(
            root / (tag + "_views.csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
            lineterminator="\n",
        )
    out = pd.concat(records, ignore_index=True)
    out.to_csv(
        root / "ledger.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
        lineterminator="\n",
    )
    write(history, root, "pulse")
    write(metrics, root, "controlled")
    write(fields, root, "decomposition")
    write(views, root, "views")
    write(normal, root, "response")
    write(vis, root, "visibility")
    return out


def auc_draws(signals, w):
    neg, pos = [np.atleast_2d(a) for a in signals]
    order = neg.ravel().argsort()
    left, right = [
        np.searchsorted(neg.ravel()[order], pos.ravel(), side)
        for side in ("left", "right")
    ]
    vals = []
    for weights in np.array_split(w, 10):
        mass = np.tile(weights, (1, len(neg)))[:, order] / len(neg)
        cdf = np.pad(mass.cumsum(1), ((0, 0), (1, 0)))
        rank = 0.5 * (cdf[:, left] + cdf[:, right])
        vals.append((rank.reshape(len(weights), len(pos), -1).mean(1) * weights).sum(1))
    return np.concatenate(vals)


def intervals(work, root):
    # Reproduce the previous background stream including draws before timing.
    from collections import defaultdict

    draws = defaultdict(list)
    rng = np.random.default_rng(409831)
    weights = {}
    for k in range(6):
        for tag, n in [
            (("weak", k), 1024),
            (("strong", k), 96),
            ("time0", 96),
            ("time1", 96),
            ("time2", 96),
            ("platform", 96),
        ]:
            if tag not in weights and tag != "platform":
                weights[tag] = (
                    np.vstack([np.ones(n), rng.multinomial(n, [1 / n] * n, BOOT)]) / n
                )
    for j in range(2):
        weights["platform", j] = (
            np.vstack([np.ones(96), rng.multinomial(96, [1 / 96] * 96, BOOT)]) / 96
        )
    for kind, seed in [("real", i) for i in (2025, 2026, 2027)] + [("syn", 2025)]:
        for i, arm in enumerate(ARMS):
            for k in range(6):
                with np.load(
                    work / ("trained" if i >= 2 else ".") / f"{kind}{seed}" / f"{k}.npz"
                ) as f:
                    for name in (
                        "weak",
                        "strong",
                        "time0",
                        "time1",
                        "time2",
                        "platform",
                    ):
                        if name == "platform" and k >= 2:
                            continue
                        task = "timing" if name.startswith("time") else name
                        w = weights[name if task == "timing" else (name, k)]
                        score = (
                            f[name + "_system"]
                            if i == 0 and task != "platform"
                            else f[f"{name}{i % 2}"][..., -1].mean(-1)
                        )
                        for direction, z in named(score, task).items():
                            if task in ("weak", "strong") and direction != "both":
                                continue
                            draws[kind, task, direction, arm].append(auc_draws(z, w))
    rows = []
    for kind, t, d in sorted(set(k[:3] for k in draws)):
        z = {a: np.mean(draws[kind, t, d, a], axis=0) for a in ARMS}
        z.update({a + "-" + b: z[a] - z[b] for a, b in PAIR})
        for v, series in z.items():
            lo, hi = np.quantile(series[1:], [0.025, 0.975])
            rows.append(
                dict(
                    kind=kind,
                    task=t,
                    direction=d,
                    comparison=v,
                    auc=series[0],
                    lo=lo,
                    hi=hi,
                )
            )
    write(rows, root, "intervals")


def summarize_all(root):
    def read(n):
        return pd.read_csv(root / (n + ".csv"), float_precision="round_trip")

    pulse = read("pulse")
    keys = ["kind", "arm", "level"]
    write(
        pulse.groupby(keys, as_index=False)[list(pulse.columns[7:])].mean(),
        root,
        "factorial",
    )
    ledger = pd.read_csv(root / "ledger.csv.gz")
    tables = []
    for index, f in ledger.groupby(keys):
        for col in GAPS:
            g = f[col]
            tables.append(
                dict(zip(keys, index))
                | dict(
                    term=col,
                    n=len(g),
                    mean=g.mean(),
                    p05=g.quantile(0.05),
                    median=g.median(),
                    p95=g.quantile(0.95),
                    positive=g.gt(0).mean(),
                )
            )
    write(tables, root, "distribution")
    fields = read("decomposition")
    group = ["kind", "arm", "group", "field"]
    raw = (
        fields[CELL + GAPS]
        .multiply(fields.n, axis=0)
        .groupby([fields[k] for k in group])
        .sum()
    )
    counts = fields.groupby(group).n.sum()
    write(raw.div(counts, axis=0).join(counts).reset_index(), root, "components")
    seedkeys = ["kind", "task", "direction", "level", "seed"]
    met = ["auc", "ap", "normal", "edited", "gap"]
    frame = read("controlled").groupby(seedkeys + ["arm"])[met].mean()
    diffs = [
        (frame.xs(a, level="arm") - frame.xs(b, level="arm"))
        .assign(arm=a + "-" + b)
        .reset_index()
        for a, b in PAIR
    ]
    seeds = pd.concat([frame.reset_index(), *diffs], ignore_index=True)
    write(seeds, root, "mechanism_seed")
    table = seeds.groupby([*seedkeys[:-1], "arm"])
    out = table[met].mean()
    out["seeds"] = table.size()
    out["auc_sd"] = table.auc.std()
    out["auc_positive"] = table.auc.apply(lambda x: (x > 0).sum())
    out = out.reset_index()
    write(out, root, "mechanisms")
    test = read("intervals").merge(
        out[out.level.eq("system")].rename(columns={"arm": "comparison"}),
        on=["kind", "task", "direction", "comparison"],
        validate="one_to_one",
    )
    assert len(test) == len(read("intervals"))
    np.testing.assert_allclose(test.auc_x, test.auc_y, atol=1e-10)
    base = pd.read_csv(DOC / "mechanisms.csv", float_precision="round_trip")
    base = base[(base.read == "official") & (base.arm == "Normal")].copy()
    base.direction = base.direction.replace({"EL-EE": "gEL", "LE-LL": "gLE"})
    same = seeds.merge(base, on=[*seedkeys, "arm"], validate="one_to_one")
    assert len(same) == len(base)
    for m in ("auc", "ap"):
        np.testing.assert_allclose(same[m + "_x"], same[m + "_y"], atol=1e-10)
    print(
        len(same), "historical metrics and", len(test), "bootstrap estimates verified"
    )
    print(
        out[
            (out.task == "timing") & (out.direction == "both") & (out.level == "system")
        ][["kind", "arm", "auc", "auc_sd", "auc_positive"]].to_string(index=False)
    )


if __name__ == "__main__":
    data, root = map(Path, sys.argv[1:3])
    if "summary" not in sys.argv:
        collect(data, root)
        intervals(data, root)
    summarize_all(root)
