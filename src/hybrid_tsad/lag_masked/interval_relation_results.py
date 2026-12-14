"""Analysis of locked predictions. No checkpoint selection, no inference."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from .weak_readout import SHA, STRATA, GRID, digest
from .interval_relation_readout import (
    PRIMARY,
    LENGTHS,
    channels,
    aggregate,
    normal_fit,
)

DOC = Path("docs/experiments/lag_masked/range_restoration")
OUT = DOC / "interval_relation"
VARIANTS = [(m, seed) for m in ("frozen", "trained") for seed in SHA] + [
    ("regression", 0),
    ("oracle", 0),
]
MET = ["auc", "ap", "fpr", "tpr", "net"]
LEVEL = ["receiver", "system"]
DIRECTIONS = ["positive", "negative", "both"]
PAIR = [
    ("training_official", "trained_official", "frozen_official"),
    ("training_absolute", "trained_absolute", "frozen_absolute"),
    ("training_interval", "trained_interval", "frozen_interval"),
    ("fusion_frozen", "frozen_interval", "frozen_official"),
    ("fusion_trained", "trained_interval", "trained_official"),
    ("fusion_trained_vs_abs", "trained_interval", "trained_absolute"),
    ("combination", "trained_interval", "frozen_official"),
    ("vs_regression", "trained_interval", "regression_interval"),
    ("vs_oracle", "trained_interval", "oracle_interval"),
    ("regression_vs_frozen", "regression_interval", "frozen_interval"),
]


def compare(normal, edits, cut, verify):
    # Equal class weights, both directions nested in a trajectory.
    n = len(normal)
    pos = edits.reshape(-1)
    a = np.sort(normal)
    b = np.sort(pos)
    u = (a.searchsorted(pos) + a.searchsorted(pos, "right")) / (2 * n)
    v = 1 - (b.searchsorted(normal) + b.searchsorted(normal, "right")) / (2 * len(b))
    auc = u.mean()
    # Duplicate each negative in the pooled two-direction comparison for AP.
    z = np.r_[pos, np.tile(normal, len(edits))]
    order = np.argsort(-z, kind="stable")
    hits = (order < len(pos)).cumsum()
    last = np.flatnonzero(np.r_[np.diff(z[order]) != 0, True])
    tp = hits[last]
    ap = (np.diff(tp, prepend=0) * tp / (1 + last)).sum() / len(pos)
    if verify:
        label = np.repeat([1, 0], len(pos))
        np.testing.assert_allclose(
            [auc, ap],
            [roc_auc_score(label, z), average_precision_score(label, z)],
            atol=1e-12,
            rtol=0,
        )
    fp = (normal > cut).astype(float)
    det = (edits > cut).mean(0)
    return [auc, ap, fp.mean(), det.mean(), (det - fp).mean()], np.stack(
        [u.reshape(-1, n).mean(0) + v - 2 * auc, det - fp], 0
    )


def train_summary(root, out):
    rows = []
    receipt = []
    for seed in SHA:
        folder = root / str(seed)
        log = [json.loads(s) for s in (folder / "curve.jsonl").read_text().splitlines()]
        assert [v["step"] for v in log] == list(range(0, 4001, 200))
        sel = min(log, key=lambda v: v["risk"])
        for item in log:
            for group in item["conditions"]:
                rows.append(
                    dict(
                        seed=seed,
                        step=item["step"],
                        selected=sel == item,
                        risk=item["risk"],
                        **dict(
                            zip(
                                ["loss", "mse_train", "contrast", "grad_norm"],
                                item["train"] or [np.nan] * 4,
                            )
                        ),
                        **group,
                    )
                )
        receipt.append(
            dict(
                seed=seed,
                step=sel["step"],
                seconds=log[-1]["seconds"],
                parent=SHA[seed],
                selected=digest(folder / "selected.pt"),
                final=digest(folder / "final.pt"),
                initial_risk=log[0]["risk"],
                selected_risk=sel["risk"],
            )
        )
    pd.DataFrame(rows).to_csv(out / "curve.csv", index=False)
    pd.DataFrame(receipt).to_csv(out / "checkpoints.csv", index=False)
    return {r["seed"]: r["selected"] for r in receipt}


def prediction(stats, meta, out):
    v = stats.astype(float).sum(0)
    for i, state in enumerate(["visible", "missing"]):
        n, s, s2, y, sy, err, sq = v[7 * i : 7 * i + 7]
        var = s2 - s * s / n
        slope = (sy - y * s / n) / var if not i else np.nan
        sigma = meta["sigma"]
        sd = sigma if not i else np.sqrt(0.64 + sigma**2)
        rmse = np.sqrt(sq / n)
        extra = {}
        if len(v) == 17 and not i:
            extra = dict(
                active=v[14] / n, correct=v[15] / n, beta_when_correct=v[16] / v[15]
            )
        out.append(
            dict(
                **meta,
                state=state,
                n=int(n),
                rmse=rmse,
                reference_sd=sd,
                ratio=rmse / sd,
                bias=err / n,
                gain=slope,
                **extra,
            )
        )


def summaries(df, keys):
    run = df.groupby(["seed"] + keys, as_index=False)[MET].mean()
    g = run.groupby(keys)
    return run, g[MET].mean().join(g[MET].std().add_suffix("_sd")).join(
        g.size().rename("repeats")
    ).reset_index()


def process(root, out):
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = train_summary(root, out)
    scores = []
    prediction_rows = []
    archive = []
    quality = []
    calrows = []
    banks = []
    units = {}
    ids_check = {}
    for kind, seed in VARIANTS:
        name = f"{kind}{seed}"
        path = root / "scores" / name
        neural = bool(seed)
        for k in range(6):
            info = json.loads((path / f"{k}.json").read_text())
            assert (info["kind"], info["seed"]) == (kind, seed)
            if neural:
                assert info["checkpoint"] == (
                    SHA[seed] if kind == "frozen" else checkpoints[seed]
                )
            for role, key in info["hashes"].items():
                assert digest(path / f"{k}_{role}.npz") == key
            banks.append(
                dict(
                    kind=kind,
                    seed=seed,
                    k=k,
                    seconds=info["seconds"],
                    checkpoint=info["checkpoint"],
                    **info["hashes"],
                )
            )

        def get(k, role):
            with np.load(path / f"{k}_{role}.npz") as data:
                x = data["values"]
                ids = data["ids"]
                cases = data["cases"]
                plan = [(0, 1)]
                if role == "history":
                    plan.append(PRIMARY)
                if role == "test":
                    plan += [(a * sign, d) for a, d in GRID for sign in [1, -1]]
                np.testing.assert_array_equal(cases, plan)
                assert x.shape == (len(plan), len(ids), 65 if neural else 56)
                assert np.isfinite(x).all()
                np.testing.assert_array_equal(ids, ids_check.setdefault((k, role), ids))
                return x, ids, data["stats"] if role == "test" else None

        scale = np.concatenate([get(k, "scale")[0][0] for k in range(6)])
        c = [get(k, "cal") for k in range(6)]
        cal = normal_fit(
            scale,
            np.concatenate([v[0][0] for v in c]),
            np.concatenate([v[1] for v in c]),
            neural,
        )
        cal["checkpoint"] = info["checkpoint"]
        (out / f"{name}.json").write_text(json.dumps(cal, indent=2) + "\n")
        for read, cut in cal["thresholds"].items():
            calrows.append([kind, seed, read, *cut])
        for k, (lag, sigma) in enumerate(STRATA):
            meta = dict(model=kind, seed=seed, lag=lag, sigma=sigma)
            x, ids, stats = get(k, "test")
            hist, hid, _ = get(k, "history")
            prediction(stats, meta, prediction_rows)
            j = 1 + 2 * GRID.index(PRIMARY)
            local = channels(x[[0, j, j + 1]], cal, "interval")
            residual = x[0, :, :48].astype(float).reshape(-1, 8, 6)
            for pos, length in enumerate(LENGTHS):
                z = (residual[:, :, pos] - cal["center"][pos]) / cal["scale"][pos]
                quality.append(
                    dict(
                        **meta,
                        length=length,
                        center=cal["center"][pos],
                        scale=cal["scale"][pos],
                        mean=z.mean(),
                        sd=z.std(ddof=1),
                        tail=(abs(z) > 1.96).mean(),
                        **{
                            label: (g.argmax(1) == ids[:, 1]).mean()
                            for label, g in zip(
                                ["clean_top", "positive_top", "negative_top"], local
                            )
                        },
                    )
                )
            for read, cut in cal["thresholds"].items():
                a = aggregate(x, ids, cal, read)
                h = aggregate(hist, hid, cal, read)
                for level, lev in enumerate(LEVEL):
                    entry = dict(**meta, read=read, level=lev)
                    m, _ = compare(h[0, :, level], h[1:, :, level], cut[level], True)
                    archive.append(dict(**entry, **dict(zip(MET, m))))
                    for g, (strength, length) in enumerate(GRID):
                        v = a[1 + 2 * g : 3 + 2 * g, :, level]
                        for label, sample in zip(DIRECTIONS, [v[:1], v[1:], v]):
                            primary = (strength, length) == PRIMARY
                            metrics, infl = compare(
                                a[0, :, level], sample, cut[level], primary
                            )
                            scores.append(
                                dict(
                                    **entry,
                                    strength=strength,
                                    length=length,
                                    direction=label,
                                    **dict(zip(MET, metrics)),
                                )
                            )
                            if primary:
                                units[k, kind + "_" + read, lev, label, seed] = infl
        print(name, flush=True)
    frame = pd.DataFrame(scores)
    assert len(frame) == 22 * 2 * 6 * 36 * 3
    keys = ["model", "read", "level", "strength", "length", "direction"]
    runs, summary = summaries(frame, keys)
    for title, table in [
        ("strata", frame),
        ("seeds", runs),
        ("sensitivity", summary),
        ("history", pd.DataFrame(archive)),
        ("prediction", pd.DataFrame(prediction_rows)),
        ("banks", pd.DataFrame(banks)),
        ("scales", pd.DataFrame(quality)),
        (
            "thresholds",
            pd.DataFrame(
                calrows, columns=["model", "seed", "read", "receiver", "system"]
            ),
        ),
    ]:
        table.to_csv(out / f"{title}.csv", index=False)
    main = summary.query("strength==0.35 and length==8").copy()
    main.to_csv(out / "main.csv", index=False)
    sub = frame.query("strength==0.35 and length==8")
    _, noise = summaries(sub, keys + ["sigma"])
    noise.to_csv(out / "noise.csv", index=False)
    # The historical comparison uses a different normal calibration set.
    historical = pd.DataFrame(archive).query('model=="frozen" and read=="official"')
    old = pd.read_csv(DOC / "weak_readout/strata.csv").query(
        'strength==0.35 and duration==8 and readout=="endpoint"'
    )
    join = historical.merge(
        old, on=["level", "seed", "lag", "sigma"], validate="one_to_one"
    )
    assert len(join) == 36
    for metric in ["auc", "ap"]:
        join[metric + "_error"] = (join[metric + "_x"] - join[metric + "_y"]).abs()
        assert join[metric + "_error"].max() < 1e-5
    join[["level", "seed", "lag", "sigma", "auc_error", "ap_error"]].to_csv(
        out / "bridge.csv", index=False
    )
    paired(sub, units, out)


def paired(sub, units, out):
    estimates = []
    per_seed = []
    index = sub.copy()
    index["arm"] = index.model + "_" + index.read
    obs = index.groupby(["arm", "level", "direction", "seed"])[MET].mean()

    def lookup(a, level, label, seed):
        sid = seed if a.startswith(("frozen", "trained")) else 0
        return obs.loc[(a, level, label, sid)].values, np.stack(
            [units[k, a, level, label, sid] for k in range(6)]
        )

    contrast = {title: {left: 1, right: -1} for title, left, right in PAIR}
    contrast["interaction"] = {
        "trained_interval": 1,
        "trained_official": -1,
        "frozen_interval": -1,
        "frozen_official": 1,
    }
    for arm in index.arm.unique():
        contrast[arm] = {arm: 1}
    for name, weights in contrast.items():
        for level in LEVEL:
            for label in DIRECTIONS:
                rows = []
                raw = []
                seeds = (
                    list(SHA)
                    if any(s.startswith(("frozen", "trained")) for s in weights)
                    else [0]
                )
                for seed in seeds:
                    vals = 0
                    inf = 0
                    for arm, c in weights.items():
                        score, unit = lookup(arm, level, label, seed)
                        vals = vals + c * score
                        inf = inf + c * unit
                    rows.append(vals)
                    raw.append(inf)
                    per_seed.append([name, level, label, seed, *vals])
                means = np.mean(rows, 0)
                avg = np.mean(raw, 0)
                width = 1.96 * np.sqrt(avg.var(-1, ddof=1).sum(0) / avg.shape[-1]) / 6
                estimates.append(
                    [
                        name,
                        level,
                        label,
                        *means,
                        means[0] - width[0],
                        means[0] + width[0],
                        means[-1] - width[1],
                        means[-1] + width[1],
                    ]
                )
    cols = ["contrast", "level", "direction"]
    pd.DataFrame(
        estimates, columns=cols + MET + ["auc_lo", "auc_hi", "net_lo", "net_hi"]
    ).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(per_seed, columns=cols + ["seed"] + MET).to_csv(
        out / "paired_seeds.csv", index=False
    )


def to_markdown(d):
    return (
        "| "
        + " | ".join(d.columns)
        + " |\n|"
        + "".join("---|" for _ in d.columns)
        + "\n"
        + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in d.values)
    )


def tables(r):
    def read(name):
        return pd.read_csv(r / (name + ".csv"))

    main = read("main")
    noise = read("noise")
    order = [
        "frozen_official",
        "frozen_interval",
        "trained_official",
        "trained_interval",
        "regression_interval",
        "oracle_interval",
        "frozen_absolute",
        "trained_absolute",
        "regression_absolute",
        "oracle_absolute",
    ]
    names = [
        "冻结 · 原评分",
        "冻结 · 区间",
        "续训 · 原评分",
        "续训 · 区间",
        "窗口回归 · 区间",
        "Oracle · 区间",
        "冻结 · 纯残差",
        "续训 · 纯残差",
        "窗口回归 · 纯残差",
        "Oracle · 纯残差",
    ]

    def subset(d, lev="system", direction="both"):
        x = d[(d.direction == direction) & (d.level == lev)].copy()
        return x.set_index(x.model + "_" + x.read).loc[order]

    sys = subset(main)
    loc = subset(main, "receiver")

    def fmt(x):
        return [f"{v:.5f}" for v in x]

    def rate(x):
        return [f"{100 * v:.3f}" for v in x]

    a = pd.DataFrame(
        {
            "预测与评分": names,
            "AUC": fmt(sys.auc),
            "AP": fmt(sys.ap),
            "FPR %": rate(sys.fpr),
            "TPR %": rate(sys.tpr),
            "净检出差 pp": rate(sys.net),
            "局部 AUC": fmt(loc.auc),
        }
    )
    a.to_csv(r / "four_cells.csv", index=False)
    b = pd.DataFrame(
        {
            "预测与评分": names,
            "正向 AUC": fmt(subset(main, direction="positive").auc),
            "负向 AUC": fmt(subset(main, direction="negative").auc),
            "低噪声 FPR %": rate(subset(noise[noise.sigma == 0.04]).fpr),
            "高噪声 FPR %": rate(subset(noise[noise.sigma == 0.4]).fpr),
        }
    )
    b.to_csv(r / "direction_noise.csv", index=False)
    rows = []
    for k, (lag, sigma) in enumerate(STRATA):
        for role, start, n in [
            ("select", 55000000, 256),
            ("scale", 56000000, 2048),
            ("cal", 57000000, 2048),
            ("test", 58000000, 1024),
            ("history", 41000000, 1024),
        ] + [(f"train_{i + 2025}", 51000000 + i * 1000000, 32000) for i in range(3)]:
            first = start + (10000 if role == "history" else 100000) * k
            rows.append(
                dict(
                    k=k,
                    lag=lag,
                    sigma=sigma,
                    role=role,
                    n=n,
                    first=first,
                    last=first + n - 1,
                )
            )
    frame = pd.DataFrame(rows)
    assert (
        frame.sort_values("first")["first"].values[1:]
        > frame.sort_values("first")["last"].values[:-1]
    ).all()
    frame.to_csv(r / "manifest.csv", index=False)
    return to_markdown(a), to_markdown(b)


def localize(root, out):
    """Post-scoring diagnostics. The permutation never enters either learned scorer."""
    rows = []
    for k, (lag, sigma) in enumerate(STRATA):
        order = []
        for i in range(1024):
            rng = np.random.default_rng(58000000 + k * 100000 + i)
            rng.normal(size=(2, 384, 4))
            order.append(rng.permutation(8))
        order = np.stack(order)
        for kind, seed in VARIANTS:
            name = f"{kind}{seed}"
            cal = json.loads((out / f"{name}.json").read_text())
            with np.load(root / "scores" / name / f"{k}_test.npz") as f:
                ids = f["ids"]
                np.testing.assert_array_equal(order.argsort(axis=-1)[:, [0, 4]], ids)
                j = 1 + 2 * GRID.index(PRIMARY)
                v = f["values"][[0, j, j + 1]]
            z = (v[..., :48].reshape(3, 1024, 8, 6) - cal["center"]) / cal["scale"]
            c = abs(z).max(-1)
            alarm = c.max(-1) > cal["thresholds"]["interval"][1]
            for q, label in enumerate(("clean", "positive", "negative")):
                winner = order[np.arange(1024), c[q].argmax(1)]
                driver = winner < 4
                receiver = winner == 4
                rows.append(
                    dict(
                        model=kind,
                        seed=seed,
                        lag=lag,
                        sigma=sigma,
                        case=label,
                        driver_wins=driver.mean(),
                        recipient_wins=receiver.mean(),
                        driver_sd=z[q, :, :, 3][order < 4].std(ddof=1),
                        follower_sd=z[q, :, :, 3][order >= 4].std(ddof=1),
                        exceedances=alarm[q].sum(),
                        driver_exceedances=(alarm[q] & driver).sum(),
                        recipient_exceedances=(alarm[q] & receiver).sum(),
                        newly_over=(alarm[q] & ~alarm[0]).sum(),
                        newly_under=(~alarm[q] & alarm[0]).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "localization.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("interval"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    process(args.root, args.out)
    tables(args.out)
    localize(args.root, args.out)
