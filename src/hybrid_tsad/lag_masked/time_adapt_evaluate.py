"""Sealed QUERY, monitoring and post-hoc attribution, one row per original unit."""

import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from .time_adapt import (
    ROOT,
    paths,
    ck,
    SEEDS,
    DOMAINS,
    members,
    read,
    INPUT,
    digest,
)
from .time_adapt_score import FIELDS, dest
from .time_adapt_pollution import clean
from .fusion_evaluate import labels, events
from .external_common_axis import subset_metrics

TAB = ROOT / "tables"
STAGES = "ZSU"
MET = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5"]


def side(score, ref):
    a = np.sort(ref)
    return (np.searchsorted(a, score, "left") + np.searchsorted(a, score, "right")) / (
        2 * len(a)
    )


def parts(x, y, pos):
    a = side(x, x[~pos])
    b = side(x, y[~pos])
    c = side(y, x[~pos])
    d = side(y, y[~pos])
    return (b - a + d - c) / 2, (c - a + d - b) / 2


def describe(v):
    if not len(v):
        return {}
    means = dict(zip(FIELDS, v.mean(0)))
    means["G"] = means["own2"] - means["joint2"]
    means["G_median"] = np.median(v[:, 3] - v[:, 4])
    means["joint2_median"] = np.median(v[:, 4])
    means["read_win"] = np.mean(v[:, 3] > v[:, 4])
    means.update(
        zip(
            ["p10", "p50", "p90", "p95", "p99"],
            np.quantile(v[:, 0], [0.1, 0.5, 0.9, 0.95, 0.99]),
        )
    )
    return means


def characters(task, seed, pool, truth, idx, pure, pos):
    info = read(INPUT / task / "identity.json")
    x = np.load(INPUT / task / "numeric.npy", mmap_mode="r")
    a = pool
    inorm = clean(truth, a)
    ax = x[a[inorm] - info["origin"]].astype(float)
    qx = x[idx[pure] - info["origin"]].astype(float)

    def corr(x):
        z = x - x.mean(0)
        y = z / np.maximum(1e-8, z.std(0))
        return (y.T @ y) / len(y)

    def rho(x):
        v = corr(x)
        return np.abs(v[np.triu_indices(len(v), 1)]).mean()

    assert len(ax) > 1 and len(qx) > 1
    spans = [b - a for a, b in events(pos)]
    mag = np.square(x[a - info["origin"]].astype(float)).mean(axis=1)
    return dict(
        exposures=len(a),
        distinct=len(np.unique(a)),
        adapt_point=truth[a].mean(),
        adapt_window=1 - inorm.mean(),
        query_point=pos.mean(),
        query_window=1 - pure.mean(),
        event_count=len(spans),
        duration_median=np.median(spans),
        longest_share=max(spans) / sum(spans),
        adapt_energy=mag.mean(),
        adapt_energy99=np.quantile(mag, 0.99),
        energy_top1=np.sort(mag)[-int(np.ceil(len(mag) / 100)) :].sum() / mag.sum(),
        adapt_corr=rho(ax),
        query_corr=rho(qx),
        corr_shift=np.abs(corr(ax) - corr(qx)).mean(),
        level_shift=np.abs(np.median(qx, 0) - np.median(ax, 0)).mean(),
        scale_shift=np.abs(qx.std(0) - ax.std(0)).mean(),
    )


def evaluate(item):
    d, s, t = item
    base = paths(d, s)
    identity = read(base / "input.json")
    plan = base / "schedule.npz"
    assert digest(plan) == identity["schedule"]
    with np.load(plan) as h:
        exposure = h["end"][h["device"] == identity["order"].index(t)]
    unit = dict(domain=d, seed=s, task=t)
    a, b = identity["devices"][t]["query"]
    idx = np.arange(a, b)
    all_y = np.asarray(labels(t)) > 0
    y = all_y[idx]
    pure = clean(all_y, idx)
    out = {k: [] for k in ["metrics", "risk", "events", "devices", "banks", "monitors"]}
    out["devices"].append(
        dict(**unit, **characters(t, s, exposure, all_y, idx, pure, y))
    )
    arrays = {}
    for k in STAGES:
        file = dest(d, s, k, t)
        h = read(file.with_suffix(".json"))
        assert h["model"] == digest(ck(d, s, k)) and h["sha"] == digest(file)
        assert [a, b] == [h["start"], h["stop"]] and h["input"] == identity["devices"][
            t
        ]["numeric"]
        out["banks"].append(h)
        with np.load(file) as z:
            v = z["values"].astype(float)
            monitor = z["monitor"]
            probe = z["monitor_values"].astype(float)
        arrays[k] = v
        key = dict(**unit, stage=k)
        assert len(v) == len(idx) and len(exposure) == identity["devices"][t]["count"]
        np.testing.assert_allclose(v[:, 0], v[:, 5] + v[:, 6], atol=2e-5, rtol=2e-5)
        for group, mask in [
            ("clean", pure),
            ("negative", ~y),
            ("event", y),
            ("trailing", (~y) & ~pure),
        ]:
            out["risk"].append(
                dict(**key, group=group, n=int(mask.sum()), **describe(v[mask]))
            )
        for group, mask in [
            ("clean", clean(all_y, monitor)),
            ("event", all_y[monitor]),
            ("affected", ~clean(all_y, monitor)),
        ]:
            out["monitors"].append(
                dict(**key, group=group, n=int(mask.sum()), **describe(probe[mask]))
            )
        r = dict(**key)
        ranks = {}
        for j, name in enumerate(FIELDS[:3]):
            p = "" if j == 0 else name + "_"
            score = v[:, j]
            q = subset_metrics(idx, score, all_y.astype(int), a, b)
            fp, tp, _ = roc_curve(y, score, drop_intermediate=False)
            r.update(
                {
                    p + col: q[col]
                    for col in ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "AP_ROC_check"]
                }
            )
            r[p + "tpr5"] = np.interp(0.05, fp, tp)
            ranks[name] = side(score, score[~y])
            np.testing.assert_allclose(ranks[name][y].mean(), q["ROC_AUC"], atol=1e-10)
        for met in MET:
            r["read_" + met] = r["joint_" + met] - r["own_" + met]
        r["points"], r["positives"] = len(y), int(y.sum())
        normal, event = parts(v[:, 1], v[:, 2], y)
        if k != "Z":
            n0, e0 = parts(arrays["Z"][:, 0], v[:, 0], y)
        if k == "U":
            n1, e1 = parts(arrays["S"][:, 0], v[:, 0], y)
        er = []
        for i, j in events(y):
            sl = slice(i, j)
            row = dict(**key, start=a + i, end=a + j, length=j - i, **describe(v[sl]))
            row.update({col + "_rank": float(z[sl].mean()) for col, z in ranks.items()})
            row.update(
                read_rank=row["joint_rank"] - row["own_rank"],
                normal_side=normal[sl].mean(),
                event_side=event[sl].mean(),
            )
            if k != "Z":
                row.update(vsZ_normal=n0[sl].mean(), vsZ_event=e0[sl].mean())
            if k == "U":
                row.update(vsS_normal=n1[sl].mean(), vsS_event=e1[sl].mean())
            er.append(row)
        f = pd.DataFrame(er)
        np.testing.assert_allclose(
            f.read_rank, f.normal_side + f.event_side, atol=1e-12
        )
        r.update(events=len(er), read_harmed=int((f.read_rank < 0).sum()))
        for col in [
            "official_rank",
            "own_rank",
            "joint_rank",
            "read_rank",
            "event_side",
            "normal_side",
        ]:
            r[col] = f[col].mean()
            r[col + "_weighted"] = np.average(f[col], weights=f.length)
        out["events"].extend(er)
        out["metrics"].append(r)
    return out


def collect():
    todo = [(d, s, t) for d in DOMAINS for s in SEEDS for t in members(d)]
    assert len(todo) == 87
    for d, s, t in todo:
        assert (paths(d, s) / "verified.json").exists()
        for k in STAGES:
            assert dest(d, s, k, t).with_suffix(".json").exists()
    TAB.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(5) as p:
        results = list(p.map(evaluate, todo))
    for k in results[0]:
        f = pd.DataFrame([r for tables in results for r in tables[k]])
        f.to_csv(TAB / (k + ".csv"), index=False)
        print(k, len(f), flush=True)


def exposures():
    """Explain observed gradient spikes on the logged steps, without changing any run."""
    from .time_adapt_pollution import replay
    from .time_adapt import write

    probes = []
    for s in SEEDS:
        for d in DOMAINS:
            path = paths(d, s) / "equivalence.json"
            if not path.exists():
                replay(d, s, verify_only=True)
            probes.append(read(path))
    write(TAB / "equivalence.json", probes)
    out = []
    totals = []
    for d in DOMAINS:
        records = []
        ids = ends = None
        for s in SEEDS:
            b = paths(d, s)
            assert (b / "verified.json").exists()
            info = read(b / "input.json")
            plan = np.load(b / "schedule.npz")
            if records:
                assert np.array_equal(plan["device"], ids) and np.array_equal(
                    plan["end"], ends
                )
            else:
                ids = plan["device"]
                ends = plan["end"]
                for j, t in enumerate(info["order"]):
                    meta = info["devices"][t]
                    energy = np.load(INPUT / t / "numeric.npy", mmap_mode="r")[
                        : meta["hi"] + 1 - meta["origin"]
                    ].astype(float)
                    energy = np.square(energy).mean(1)
                    energy = np.convolve(energy, np.ones(192) / 192, mode="full")[
                        : len(energy)
                    ]
                    records.append((energy, np.asarray(labels(t)) > 0, meta["origin"]))
                    at = ends[ids == j]
                    e = energy[at - meta["origin"]]
                    good = clean(records[-1][1], at)
                    totals.append(
                        dict(
                            domain=d,
                            task=t,
                            windows=len(at),
                            total=e.sum(),
                            energy_mean=e.mean(),
                            p99=np.quantile(e, 0.99),
                            maximum=e.max(),
                            clean_share=e[good].sum() / e.sum(),
                            clean_fraction=good.mean(),
                        )
                    )
            for row in (b / "GenericU/curve.jsonl").read_text().splitlines():
                v = json.loads(row)
                step = v["step"] - 1
                mag = []
                dirty = []
                for j, a in zip(ids[step], ends[step]):
                    energy, y, origin = records[j]
                    mag.append(energy[a - origin])
                    dirty.append(y[a - 191 : a + 1].any())
                top = np.argmax(mag)
                out.append(
                    dict(
                        domain=d,
                        seed=s,
                        step=step + 1,
                        grad=v["grad"],
                        target=v["target"],
                        energy=np.mean(mag),
                        top_share=mag[top] / sum(mag),
                        top_task=info["order"][ids[step, top]],
                        top_dirty=dirty[top],
                        fraction=np.mean(dirty),
                    )
                )
    TAB.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(out).to_csv(TAB / "log_context.csv", index=False)
    df = pd.DataFrame(totals)
    df["share"] = df.total / df.groupby("domain").total.transform("sum")
    df.to_csv(TAB / "input_energy.csv", index=False)


if __name__ == "__main__":
    import sys

    if "exposures" in sys.argv:
        exposures()
    else:
        collect()
