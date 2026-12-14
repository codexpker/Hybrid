"""Rebuild all diagnostic tables from the frozen predictions, without torch."""

from pathlib import Path
import argparse
import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.special import ndtr
from .conditional_gap import DOC, SHA, STRATA, ROLES, digest, inputs

OUT = DOC / "conditional_gap"
SCORES = ["official"] + [
    f"{m}_{key}"
    for m in ["model", "oracle"]
    for key in ("signed", "two", "abs", "z_signed", "z_two", "z_abs")
]
LEVEL = ["receiver", "system"]
MET = ["auc", "ap", "fpr", "tpr", "net"]


def oracle(x, order, masks, lag, sigma):
    """Map all four pairs, using the complement which hides the output."""
    n = len(x)
    mu = np.zeros((n, 5, 8, 192), np.float32)
    var = np.ones_like(mu)
    visible = np.zeros(mu.shape, bool)
    for d in range(8):
        for f in range(8):
            rows = np.nonzero(
                np.any((order[:, :4] == d) & (order[:, 4:] == f), axis=1)
            )[0]
            if not len(rows):
                continue
            var[rows, :, f] = 0.64 + sigma**2
            for m, mask in enumerate(masks):
                dest = np.arange(lag, 192)
                keep = mask[f, dest // 16] != mask[d, (dest - lag) // 16]
                t = dest[keep][None, :]
                r = rows[:, None]
                mu[r, m, f, t] = 0.8 * x[r, t - lag, d]
                var[r, m, f, t] = sigma**2
                visible[r, m, f, t] = True
    return mu, var, visible


def assert_oracle(x, order, masks, lag, sigma, mu, var, vis):
    # Independent scalar indexing with a full-window view. No target values.
    for i in range(8):
        for m, bits in enumerate(masks):
            for d, f in zip(order[i, :4], order[i, 4:]):
                assert np.all(mu[i, m, d] == 0) and np.all(var[i, m, d] == 1)
                for t in range(192):
                    s = t - lag
                    ok = s >= 0 and bits[f, t // 16] != bits[d, s // 16]
                    assert ok == vis[i, m, f, t]
                    assert (
                        abs(mu[i, m, f, t] - (0.8 * float(x[i, s, d]) if ok else 0))
                        < 1e-6
                    )
                    assert (
                        abs(var[i, m, f, t] - (sigma**2 + (0 if ok else 0.64))) < 1e-6
                    )


def errors(records, k, seed, saved, rows):
    lag, sigma = STRATA[k]
    e, mu, var, vis, pred, driver = saved
    for span in (192, 8, 1):
        for m in range(6):
            pick = slice(None) if m == 5 else slice(m, m + 1)
            ix = (slice(None), pick, slice(-span, None))
            for cond in ("all", "visible", "missing"):
                mask = vis[ix]
                ok = (
                    mask
                    if cond == "visible"
                    else ~mask
                    if cond == "missing"
                    else np.ones_like(mask)
                )
                if not ok.any():
                    continue

                def sub(val):
                    return val[ix][ok].astype(float)

                y, op, v, yp, u = map(sub, (e, mu, var, pred, driver))
                for name, hat in (("model", yp), ("oracle", op)):
                    r = y - hat
                    z = r / np.sqrt(v)
                    slope = np.nan
                    if cond == "visible":
                        slope = ((hat - hat.mean()) * (u - u.mean())).mean() / u.var()
                    q = np.quantile(r, [0.05, 0.5, 0.95])
                    rows.append(
                        dict(
                            seed=seed,
                            lag=lag,
                            sigma=sigma,
                            span=span,
                            mask=m if m < 5 else "all",
                            condition=cond,
                            predictor=name,
                            n=len(v),
                            fraction=ok.mean(),
                            visible=mask.mean(),
                            rmse=np.sqrt(np.mean(r * r)),
                            theory_rmse=np.sqrt(v.mean()),
                            theory_var=v.mean(),
                            empirical_var=r.var(),
                            bias=r.mean(),
                            mae=abs(r).mean(),
                            p05=q[0],
                            p50=q[1],
                            p95=q[2],
                            z_mean=z.mean(),
                            z_sd=z.std(),
                            z_rms=np.sqrt(np.mean(z * z)),
                            coverage=(abs(z) <= 1.95996398454).mean(),
                            gain=slope,
                        )
                    )


def scores(local, official, r, ro, sd, ids):
    # n x 5 x 8.  Last row is the five-mask reduction.
    def addavg(x):
        return np.concatenate([x, x.mean(1, keepdims=True)], 1)

    values = [addavg(local)]
    for err in (r, ro):
        for u in (err, err / sd):
            values.extend([addavg(u), abs(addavg(u)), addavg(abs(u))])
    y = np.stack(values, -1)
    system = y.mean(2)
    np.testing.assert_allclose(system[:, 5, 0], official, atol=2e-6)
    system[:, 5, 0] = official
    return np.stack([y[np.arange(len(ids)), :, ids, :], system], 2)


def collect(root, k, role, masks, measures, prediction, manifest):
    lag, sigma = STRATA[k]
    x, order = inputs(k, role)
    n = len(x)
    mu, var, vis = oracle(x, order, masks, lag, sigma)
    assert_oracle(x, order, masks, lag, sigma, mu, var, vis)
    first = (31000000 if role == "fit" else 41000000) + 10000 * k
    idx = np.arange(n)
    ids = order[:, 4]
    truth = x.transpose(0, 2, 1)[:, None, :, :]
    ro = truth - mu
    sd = np.sqrt(var)
    if role != "weak":
        np.savez(root / "oracle" / f"{k}_{role}.npz", mu=mu, var=var, visible=vis)
    else:
        with np.load(root / "oracle" / f"{k}_clean.npz") as ref:
            for key, value in zip(["mu", "var", "visible"], [mu, var, vis]):
                assert np.array_equal(ref[key], value)
    np.savez(
        root / "oracle" / f"{k}_{role}_input.npz",
        x=x,
        order=order,
        generator_seed=first + idx,
        signed=ro,
        absolute=abs(ro),
        z=ro / sd,
    )
    vi = vis[idx, :, ids, -1]
    for i in idx:
        manifest.append(
            [k, role, i, first + i, lag, sigma, *order[i], *vi[i].astype(int)]
        )
    by_seed = {}
    for seed in SHA:
        with np.load(root / str(seed) / f"{k}_{role}.npz") as bank:
            pred, cos, local, official = [
                bank[j] for j in ("pred", "cos", "local", "official")
            ]
        r = truth - pred
        assert r.shape == (n, 5, 8, 192)
        np.testing.assert_allclose(abs(r[..., -1]) + cos[..., -1], local, atol=1e-6)
        np.savez(
            root / str(seed) / f"{k}_{role}_error.npz",
            signed=r,
            absolute=abs(r),
            z=r / sd,
        )
        by_seed[seed] = scores(
            local, official, r[..., -1], ro[..., -1], sd[..., -1], ids
        )
        if role == "clean":

            def recv(val):
                return val[idx, :, ids, :]

            u = np.zeros_like(recv(mu))
            # Only compute the slope on legal driver positions.
            u[recv(vis)] = recv(mu)[recv(vis)] / 0.8
            y = np.broadcast_to(x[idx, :, ids][:, None, :], u.shape)
            errors(
                root,
                k,
                seed,
                (y, recv(mu), recv(var), recv(vis), recv(pred), u),
                measures,
            )
        for m in range(6):
            pick = slice(None) if m == 5 else slice(m, m + 1)
            for kind, err in (("model", r), ("oracle", ro)):
                for lev, part in (
                    ("system", err[:, pick]),
                    ("receiver", err[idx, pick, ids, :]),
                ):
                    prediction.append(
                        dict(
                            seed=seed,
                            lag=lag,
                            sigma=sigma,
                            role=role,
                            level=lev,
                            predictor=kind,
                            mask=m if m < 5 else "all",
                            rmse=np.sqrt(np.mean(part**2, dtype=float)),
                            mae=np.mean(abs(part), dtype=float),
                            endpoint_rmse=np.sqrt(
                                np.mean(part[..., -1] ** 2, dtype=float)
                            ),
                            endpoint_mae=np.mean(abs(part[..., -1]), dtype=float),
                            theory_clean_rmse=np.sqrt(
                                np.mean(
                                    var[:, pick]
                                    if lev == "system"
                                    else var[idx, pick, ids, :],
                                    dtype=float,
                                )
                            ),
                        )
                    )
    return by_seed, vi


def extract(root, out):
    out.mkdir(parents=True, exist_ok=True)
    (root / "oracle").mkdir(exist_ok=True)
    rows, measures, prediction, manifest = [], [], [], []
    masks = np.load(root / "2025/masks.npy")
    assert masks.shape == (5, 8, 12) and (masks.sum(-1) == 6).all()
    for seed, sha in SHA.items():
        base = root / str(seed)
        rec = json.loads((base / "receipt.json").read_text())
        assert rec["seed"] == seed and rec["checkpoint"] == sha
        assert np.array_equal(np.load(base / "masks.npy"), masks)
        for name, h in rec.pop("hashes").items():
            assert digest(base / name) == h
        rows.append(rec)
    pd.DataFrame(rows).to_csv(out / "identity.csv", index=False)
    pd.DataFrame(
        [
            (m, c, *bits.astype(int))
            for m, mask in enumerate(masks)
            for c, bits in enumerate(mask)
        ],
        columns=["mask", "channel", *[f"patch{j}" for j in range(12)]],
    ).to_csv(out / "masks.csv", index=False)
    for k in range(6):
        for role in ROLES:
            score, vis = collect(root, k, role, masks, measures, prediction, manifest)
            np.savez(
                root / "oracle" / f"{k}_{role}_scores.npz",
                visible=vis,
                **{str(key): v for key, v in score.items()},
            )
            print(k, role, flush=True)
    pd.DataFrame(measures).to_csv(out / "errors.csv", index=False)
    pd.DataFrame(prediction).to_csv(out / "prediction.csv", index=False)
    frame = pd.DataFrame(
        manifest,
        columns=[
            "stratum",
            "role",
            "row",
            "generator_seed",
            "lag",
            "sigma",
            *[f"channel_{j}" for j in range(8)],
            *[f"visible_{m}" for m in range(5)],
        ],
    )
    frame.to_csv(out / "records.csv", index=False)
    old = pd.read_csv(DOC / "weak_readout/inputs.csv")
    for key, r in (("fit", "fit"), ("test", "clean")):
        np.testing.assert_array_equal(
            old.loc[old.role == key, ["generator_seed", "sender", "receiver"]].values,
            frame.loc[
                frame.role == r, ["generator_seed", "channel_0", "channel_4"]
            ].values,
        )


def metrics(pos, neg, cut):
    # One column per level and score. Handle ties as groups for both AP and AUC.
    n = len(pos)
    data = np.concatenate([pos, neg]).reshape(2 * n, -1)
    order = np.argsort(-data, axis=0, kind="stable")
    ranked = np.take_along_axis(data, order, axis=0)
    last = np.r_[ranked[:-1] != ranked[1:], np.ones((1, data.shape[1]), bool)]
    hits = (order < n).cumsum(0)
    end = np.arange(1, 2 * n + 1)[:, None]
    prev = np.maximum.accumulate(np.where(last, hits, 0), axis=0)
    dp = np.diff(prev, axis=0, prepend=0)
    hits / n
    fp = (end - hits) / n
    prev_fp = np.maximum.accumulate(np.where(last, fp, 0), axis=0)
    auc = 1 - ((fp + np.roll(prev_fp, 1, axis=0) * (end > 1)) * 0.5 * dp).sum(0) / n
    ap = (dp * hits / end).sum(0) / n
    tpr = (pos > cut).mean(0)
    fpr = (neg > cut).mean(0)
    return np.stack(
        [auc.reshape(tpr.shape), ap.reshape(tpr.shape), fpr, tpr, tpr - fpr], -1
    )


def recover_official(prev, root):
    # Preserve the previously reported floating-point ordering including ties.
    exact = {}
    for seed in SHA:
        base = prev / str(seed)
        rec = json.loads((base / "receipt.json").read_text())
        assert rec["checkpoint"] == SHA[seed]
        for k in range(6):
            path = base / f"{k}.npz"
            assert digest(path) == rec["hashes"][k]
            with np.load(path) as f:
                for role in ROLES:
                    z = (
                        f["fit"]
                        if role == "fit"
                        else f["test"][0 if role == "clean" else 16]
                    )
                    ids = f["fit_ids"] if role == "fit" else f["ids"]
                    exact[f"{seed}_{k}_{role}"] = np.stack(
                        [z[np.arange(len(z)), ids[:, 1] * 4], z[:, 32]], axis=-1
                    )
    np.savez(root / "official.npz", **exact)


def influence(pos, neg, cut):
    # Pair the two class placements for each original trajectory.
    def rank(a, b):
        s = np.sort(a)
        return (s.searchsorted(b) + s.searchsorted(b, "right")) / (2 * len(s))

    h = np.empty(pos.shape)
    for i, j in np.ndindex(pos.shape[1:]):
        x = pos[:, i, j]
        y = neg[:, i, j]
        h[:, i, j] = rank(y, x) + 1 - rank(x, y)
    net = (pos > cut).astype(float) - (neg > cut)
    return np.stack([h, net], -1)


def paired(tab, units, out):
    records = []
    for left, right in [("main", None), ("paired_visible", "paired_missing")]:
        for i, j in np.ndindex(2, len(SCORES)):

            def row(k):
                return tab[
                    (tab.condition == k)
                    & (tab.level == LEVEL[i])
                    & (tab.score == SCORES[j])
                ].iloc[0]

            u = row(left)
            for m, metric in enumerate(("auc", "net")):
                effect = u[metric] - (row(right)[metric] if right else 0)
                variance = 0.0
                for k in range(6):
                    x = units[k, left][:, i, j, m]
                    if right:
                        x = x - units[k, right][:, i, j, m]
                    variance += x.var(ddof=1) / len(x) / 36
                width = 1.96 * np.sqrt(variance)
                records.append(
                    [
                        left if right is None else "visible_minus_missing",
                        LEVEL[i],
                        SCORES[j],
                        metric,
                        effect,
                        effect - width,
                        effect + width,
                    ]
                )
    pd.DataFrame(
        records, columns=["contrast", "level", "score", "metric", "value", "lo", "hi"]
    ).to_csv(out / "paired.csv", index=False)


def evaluate(root, out):
    out.mkdir(exist_ok=True, parents=True)
    units = {}
    exact = dict(np.load(root / "official.npz"))

    def restore(data, k, role, seed):
        archived = exact[f"{seed}_{k}_{role}"]
        np.testing.assert_allclose(archived, data[:, 5, :, 0], rtol=0, atol=2e-6)
        data[:, 5, :, 0] = archived
        return data

    raw = []
    cuts = []
    checks = []

    def load(k, role):
        return np.load(root / "oracle" / f"{k}_{role}_scores.npz")

    for seed in SHA:
        fit = np.concatenate(
            [restore(load(k, "fit")[str(seed)], k, "fit", seed) for k in range(6)]
        )
        rank = math.ceil(0.95 * (len(fit) + 1))
        cut = np.sort(fit, axis=0)[rank - 1]
        for m, i, j in np.ndindex(cut.shape):
            cuts.append(
                [
                    seed,
                    m if m < 5 else "all",
                    LEVEL[i],
                    SCORES[j],
                    len(fit),
                    rank,
                    cut[m, i, j],
                ]
            )
        for k, (lag, sigma) in enumerate(STRATA):
            with load(k, "clean") as a, load(k, "weak") as b:
                clean, weak, v = a[str(seed)], b[str(seed)], a["visible"]
                assert np.array_equal(v, b["visible"])
            restore(clean, k, "clean", seed)
            restore(weak, k, "weak", seed)
            count = v.sum(1)
            mixed = (count > 0) & (count < 5)

            def add(key, mask, sel, pos, neg, threshold):
                if not sel.any():
                    return
                if np.ndim(threshold) == 3:
                    threshold = threshold[sel]
                val = metrics(pos[sel], neg[sel], threshold)
                if key in ("main", "paired_visible", "paired_missing"):
                    units[k, key] = (
                        units.get((k, key), 0)
                        + influence(pos[sel], neg[sel], threshold) / 3
                    )
                if key == "main":
                    y = np.repeat([1, 0], len(pos))
                    d = np.concatenate([pos, neg])
                    for i, j in np.ndindex(val.shape[:-1]):
                        assert abs(roc_auc_score(y, d[:, i, j]) - val[i, j, 0]) < 1e-12
                        assert (
                            abs(average_precision_score(y, d[:, i, j]) - val[i, j, 1])
                            < 1e-12
                        )
                for i, j in np.ndindex(val.shape[:-1]):
                    raw.append(
                        [
                            seed,
                            lag,
                            sigma,
                            key,
                            mask,
                            LEVEL[i],
                            SCORES[j],
                            int(sel.sum()),
                            *val[i, j],
                        ]
                    )

            add("main", "all", count >= 0, weak[:, 5], clean[:, 5], cut[5])
            for cnt in range(6):
                add(f"seen_{cnt}", "all", count == cnt, weak[:, 5], clean[:, 5], cut[5])
            for m in range(5):
                for label, sel in (("visible", v[:, m]), ("missing", ~v[:, m])):
                    add(label, m, sel, weak[:, m], clean[:, m], cut[m])
            # First eligible mask in each state, fixed ordering, identical records.
            for cond, legal in [("paired_visible", v), ("paired_missing", ~v)]:
                ix = legal.argmax(1)
                i = np.arange(len(ix))
                add(cond, "first", mixed, weak[i, ix], clean[i, ix], cut[ix])
            for sigma_vis in (True, False):
                scale = sigma if sigma_vis else np.sqrt(0.64 + sigma**2)
                delta = 0.35 * sigma / scale
                p = ndtr(delta / np.sqrt(2))
                checks.append(
                    [seed, lag, sigma, sigma_vis, scale, delta, p, p * p + (1 - p) ** 2]
                )
    keys = ["seed", "lag", "sigma", "condition", "mask", "level", "score", "n"] + MET
    raw = pd.DataFrame(raw, columns=keys)
    raw.to_csv(out / "detection.csv", index=False)
    pd.DataFrame(
        cuts, columns=["seed", "mask", "level", "score", "fit", "rank", "cutoff"]
    ).to_csv(out / "thresholds.csv", index=False)
    pd.DataFrame(
        checks,
        columns=["seed", "lag", "sigma", "visible", "sd", "d", "one_auc", "two_auc"],
    ).drop(columns="seed").drop_duplicates().to_csv(out / "theory.csv", index=False)
    index = ["condition", "level", "score"]
    # Within each lag-noise stratum weight mask diagnostics by support.
    g = ["seed", "lag", "sigma"] + index
    ww = raw.copy()
    ww[MET] = ww[MET].mul(ww.n, axis=0)
    group = ww.groupby(g)[["n"] + MET].sum()
    group[MET] = group[MET].div(group.n, axis=0)
    group = group.reset_index()
    avg = group.groupby(["seed"] + index)[MET].mean()
    avg["strata"] = group.groupby(["seed"] + index).size()
    avg["n"] = group.groupby(["seed"] + index).n.sum()
    avg.reset_index().to_csv(out / "runs.csv", index=False)
    full = avg.reset_index().groupby(index)
    tab = (
        full[MET]
        .mean()
        .join(full[MET].std().add_suffix("_sd"))
        .join(full[["n", "strata"]].first())
        .reset_index()
    )
    paired(tab, units, out)
    tab.to_csv(out / "summary.csv", index=False)
    main = tab.query('condition=="main"')
    main.to_csv(out / "main.csv", index=False)
    ref = pd.read_csv(DOC / "weak_readout/strata.csv").query(
        'strength==0.35 and duration==8 and readout=="endpoint"'
    )
    old = raw.query('condition=="main" and score=="official"').merge(
        ref, on=["seed", "lag", "sigma", "level"], validate="one_to_one"
    )
    assert len(old) == 36
    for key in MET:
        np.testing.assert_allclose(old[key + "_x"], old[key + "_y"], atol=1e-10)
    print("Checked all official cells")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("records"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--prev", type=Path, default=Path("results/weak_readout"))
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    if not args.scores_only:
        if not (args.root / "official.npz").exists():
            recover_official(args.prev, args.root)
        extract(args.root, args.out)
    evaluate(args.root, args.out)
