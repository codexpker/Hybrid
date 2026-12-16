"""Build a shared matched plan using only raw signals, panel bounds and evaluation labels."""

import sys
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .common import (
    BLOCK,
    COV,
    OUT,
    PLAN,
    WIDTHS,
    W,
    archive,
    axis,
    entries,
    mean_event,
    signal,
    table,
    tasks,
)


def covariates(x, ends):
    """Per-channel marginal dynamics, calculated once on the union of endpoint axes."""
    a = np.asarray(x[ends[0] - W + 1 : ends[-1] + 1], np.float64)
    assert np.isfinite(a).all()
    ans = []
    for start in range(0, len(ends), 512):
        t = ends[start : start + 512] - ends[0]
        block = a[t[:, None] + np.arange(W)]
        tail = block[:, -32:]
        d = np.abs(tail[:, 16:].mean(1) - tail[:, :16].mean(1))
        s = np.maximum(block[:, :160].std(1), 0.05)
        r = np.sqrt(np.mean(np.diff(tail, axis=1) ** 2, axis=1))
        q = np.quantile(np.stack([d, d / s, r, s]), 0.9, axis=2)
        ans.append(
            np.column_stack([np.log1p(np.median(d, 1)), np.log1p(q.T), (d > s).mean(1)])
        )
    z = np.concatenate(ans)
    assert z.shape == (len(ends), len(COV)) and np.isfinite(z).all()
    return z


def allowed(y, times):
    assert times.min() >= W - 1
    cs = np.r_[0, np.cumsum(y, dtype=np.int64)]
    return cs[times + 1] == cs[times + 1 - W]


def nearest(x, case, ctl, scales):
    """Exact L-infinity NN subject to disjoint inputs and the widest fixed caliper."""
    z = x / scales
    pool = z[ctl]
    distance = np.full(len(case), np.inf)
    match = np.full(len(case), -1, dtype=int)
    if not len(ctl) or not len(case):
        return match, distance
    # At most 2W-1 candidate times overlap. Query two first and expand on ties or overlap.
    tree = cKDTree(pool)
    ds, ids = tree.query(
        z[case], k=2, p=np.inf, distance_upper_bound=np.nextafter(max(WIDTHS), np.inf)
    )
    unique = np.isfinite(ds[:, 0]) & (ds[:, 0] < ds[:, 1])
    unique &= np.abs(case - ctl[ids[:, 0].clip(max=len(ctl) - 1)]) >= W
    match[unique] = ctl[ids[unique, 0]]
    distance[unique] = ds[unique, 0]
    for i in np.flatnonzero((~unique) & np.isfinite(ds[:, 0])):
        t = case[i]
        # Obtain minimum admissible distance, then include *all* ties.
        best = ds[i, 0]
        if abs(ctl[ids[i, 0]] - t) < W:
            d, j = tree.query(
                z[t],
                k=2 * W,
                p=np.inf,
                distance_upper_bound=np.nextafter(max(WIDTHS), np.inf),
            )
            ok = np.isfinite(d) & (np.abs(ctl[j.clip(max=len(ctl) - 1)] - t) >= W)
            if not ok.any():
                continue
            best = d[ok].min()
        jj = tree.query_ball_point(z[t], np.nextafter(best, np.inf), p=np.inf)
        times = ctl[jj]
        times = times[np.abs(times - t) >= W]
        dx = z[times] - z[t]
        linf = np.max(np.abs(dx), axis=1)
        rank = np.lexsort((times, np.sum(dx**2, axis=1), linf))
        match[i], distance[i] = times[rank[0]], linf[rank[0]]
    assert np.all(np.abs(case[match >= 0] - match[match >= 0]) >= W)
    return match, distance


def support(task, t, bounds, y, values, channels):
    a, b = bounds
    grid = np.arange(a, b)
    case = grid[y[grid] != 0]
    clean = grid[allowed(y, grid)]
    starts, stops = np.flatnonzero(np.diff(np.r_[0, y[grid], 0])).reshape(-1, 2).T + a
    event = np.searchsorted(starts, case, side="right") - 1
    assert len(clean) and len(case) and np.all(case < stops[event])
    normal = values[clean - t]
    scale = np.maximum(
        np.diff(np.quantile(normal, [0.1, 0.9], axis=0), axis=0)[0] / 2.563,
        [0.05] * 5 + [1 / channels],
    )
    m, dist = nearest(values, case - t, clean - t, scale)
    ctl = np.where(m < 0, -1, m + t)
    keep = ctl >= 0
    assert np.isin(ctl[keep], clean).all() and np.all(y[case])
    return dict(
        bounds=np.array(bounds),
        case=case,
        ctl=ctl,
        dist=dist,
        event=event,
        clean=clean,
        starts=starts,
        stops=stops,
        scale=scale,
    )


def balance(task, panel, plan, stats, t):
    base = dict(task=task, panel=panel)
    metrics, coverage, events = [], [], []
    case, event, scale, clean = (plan[k] for k in ("case", "event", "scale", "clean"))
    x = stats[case - t]
    normal = stats[clean - t]
    all_before = mean_event(x, event).mean(0)
    control = normal.mean(0)
    # A diagnostic for serial dependence at the prespecified block length.
    a = clean[np.isin(clean + BLOCK, clean)]
    acf = np.full(len(COV), np.nan)
    if len(a) > 2:
        left, right = stats[a - t], stats[a + BLOCK - t]
        good = (left.std(0) > 1e-12) & (right.std(0) > 1e-12)
        if good.any():
            acf[good] = np.mean(
                ((left - left.mean(0))[:, good] / left.std(0)[good])
                * ((right - right.mean(0))[:, good] / right.std(0)[good]),
                axis=0,
            )
    for width in WIDTHS:
        key = dict(**base, width=width)
        ok = plan["dist"] <= width
        match, e = plan["ctl"][ok], event[ok]
        counts = np.unique(match, return_counts=True)[1]
        coverage.append(
            dict(
                **key,
                n_cases=len(case),
                n_pairs=len(match),
                n_events=len(plan["starts"]),
                n_supported=len(np.unique(e)),
                n_clean=len(clean),
                n_used=len(counts),
                n_blocks=len(np.unique(match // BLOCK)),
                max_reuse=int(counts.max(initial=0)),
                point_coverage=float(ok.mean()),
                event_coverage=len(np.unique(e)) / len(plan["starts"]),
                avg_event_coverage=mean_event(ok.astype(float), event).mean(),
                mean_distance=mean_event(plan["dist"][ok], e).mean()
                if len(e)
                else None,
            )
        )
        for i, (st, en) in enumerate(zip(plan["starts"], plan["stops"])):
            ix = (event == i) & ok
            used = plan["ctl"][ix]
            events.append(
                dict(
                    **key,
                    event=i,
                    start=st,
                    stop=en,
                    duration=en - st,
                    n_pairs=len(used),
                    unique_controls=len(np.unique(used)),
                    n_blocks=len(np.unique(used // BLOCK)),
                    coverage=ix.sum() / (en - st),
                    support="matched" if len(used) else "no_support",
                )
            )
        for j, name in enumerate(COV):
            row = dict(
                **key,
                covariate=name,
                scale=scale[j],
                case_all=all_before[j],
                normal_all=control[j],
                gap_all=(all_before[j] - control[j]) / scale[j],
                normal_lag1536=acf[j],
                n_lag_pairs=len(a),
            )
            if len(e):
                cx = x[ok, j]
                nx = stats[match - t, j]
                d = (cx - nx) / scale[j]
                row.update(
                    case_matched=mean_event(cx, e).mean(),
                    normal_matched=mean_event(nx, e).mean(),
                    before=(mean_event(cx, e).mean() - control[j]) / scale[j],
                    after=mean_event(d, e).mean(),
                    mean_abs=mean_event(abs(d), e).mean(),
                    maximum=np.abs(d).max(),
                )
                assert row["maximum"] <= width + 1e-10
            metrics.append(row)
    return metrics, coverage, events


def run(index, parts):
    from ...native_fraction.measure import labels

    registry = []
    rows = [[], [], []]
    for task in tasks()[index::parts]:
        start = perf_counter()
        x = signal(task)
        y = np.asarray(labels(task), dtype=np.int64)
        t, end, panels = axis(task)
        assert len(x) == len(y) and set(np.unique(y)) == {0, 1}
        features = covariates(x, np.arange(t, end))
        cov_id = archive(PLAN / f"{task}.npz", start=t, stop=end, cov=features)
        for panel, bounds in panels.items():
            p = support(task, t, bounds, y, features, x.shape[1])
            key = archive(PLAN / f"{task}_{panel}.npz", **p)
            registry.append(
                dict(
                    task=task,
                    panel=panel,
                    start=bounds[0],
                    stop=bounds[1],
                    channels=x.shape[1],
                    input_sha=entries(task)[0]["input"],
                    covariates_sha=cov_id,
                    plan_sha=key,
                )
            )
            for target, r in zip(rows, balance(task, panel, p, features, t)):
                target.extend(r)
        print(task, end - t, round(perf_counter() - start, 2), flush=True)
    for name, data in zip(
        ["plan_index", "balance", "coverage", "event_support"], [registry, *rows]
    ):
        table(f"{name}_{index}", data, OUT / "shards")


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
