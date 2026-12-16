"""Same fixed local shifts, signed offsets and conditional A2 controls for every endpoint."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from ..guided_metrics import levels, compare
from ..weak_readout import STRATA
from ..correspondence_paired import bootstrap
from ..time_generic_attribution.mechanisms import INDEX, COLS, response
from ..time_generic_attribution.contrasts import split
from ..time_generic_attribution.design import digest, info
from .design import TABLES, ROOT, ARCHIVE, ARMS, SEEDS
from .score import endpoints
from .evaluate import PAIR

PREV = ARCHIVE / "time_generic_attribution"
CACHE = ROOT / "controlled"
INPUTS = ("confirm", "strong", "timing0", "timing1", "timing2")
REPL = 1000


def series(ready=False):
    old = pd.read_csv(PREV / "synthetic_banks.csv")
    parents = []
    for name in ("Base", "Generic"):
        sub = old.loc[old.representation.eq("Time") & old.objective.eq(name)]
        assert len(sub) == 6
        row = sub.iloc[0]
        parents.append(
            (
                "syn",
                2025,
                name,
                Path(row.base).parent,
                Path(row.strong).parent,
                row.model,
            )
        )
    for c in endpoints():
        if ready and not (c.controlled / "positive/fixed/done.json").exists():
            continue
        parents.append(
            (
                c.kind,
                c.seed,
                c.arm,
                c.controlled / "fixed2025",
                c.controlled / "positive/fixed",
                c.identity(),
            )
        )
    return parents


def evaluate(spec):
    kind, seed, arm, bank, strong, sha = spec
    begin = monotonic()
    tag = f"{kind}_{seed}_{arm}"
    folder = CACHE / tag
    folder.mkdir(exist_ok=True, parents=True)
    meta = info(strong / "done.json")
    run = info(bank / "done.json")
    assert (
        run["model"] == sha == meta["model"]
        and digest(bank / "calibration.pt") == meta["fit"]
    )
    parent = series(ready=True)[0][3]
    old = pd.read_csv(PREV / "synthetic_banks.csv")
    ref = old[(old.representation == "Time") & (old.objective == arm)]
    obs = []
    details = []
    logs = []
    variates = defaultdict(list)
    # Identical draw order to the frozen banks. Cells/seed/arm never resampled apart.
    rng = np.random.default_rng(409831)
    weights = {}
    who = dict(kind=kind, seed=seed, arm=arm)
    for k, (lag, noise) in enumerate(STRATA):
        left = bank / f"{k}.npz"
        right = strong / f"{k}.npz"
        a, b = digest(left), digest(right)
        assert meta["banks"][k] == dict(stratum=k, bank=a, positive=b)
        if arm not in ARMS:
            r = ref.loc[ref.lag.eq(lag) & ref.noise.eq(noise)].iloc[0]
            assert (r.sha256, r.positive_sha, r.cal_sha) == (a, b, meta["fit"])
        ids = dict(**who, lag=lag, noise=noise)
        logs.append(
            dict(
                **ids,
                model=sha,
                base=left.as_posix(),
                sha256=a,
                strong=right.as_posix(),
                positive_sha=b,
                cal_sha=meta["fit"],
                reused=arm not in ARMS,
                bank_seconds=run["seconds"],
                positive_seconds=meta["seconds"],
            )
        )
        with (
            np.load(left) as data,
            np.load(right) as pos,
            np.load(parent / f"{k}.npz") as tpl,
        ):
            details.append(dict(**ids, **response(data)))
            for key in ("confirm_order", "receiver0", "receiver1", "receiver2"):
                np.testing.assert_array_equal(data[key], tpl[key])
            for idx in INPUTS:
                delay = idx.startswith("timing")
                arr = data["confirm" if idx == "strong" else idx]
                if idx == "strong":
                    arr = arr[:, :96].copy()
                    arr[1:, :, [0, 1, 5], :] = pos["scores"]
                recv = (
                    data["receiver" + idx[-1]]
                    if delay
                    else data["confirm_order"][: arr.shape[1], 4]
                )
                n = len(recv)
                assert n == (1024 if idx == "confirm" else 96)
                stream = idx if delay else (idx, k)
                if stream not in weights:
                    weights[stream] = (
                        np.vstack([np.ones(n), rng.multinomial(n, [1 / n] * n, REPL)])
                        / n
                    )
                task = "timing" if delay else ("strong" if idx == "strong" else "weak")
                for rule, column in (("official", 0), ("A2", 5)):
                    for level, z in levels(arr, recv, column).items():
                        cut = data["threshold"][int(level == "system"), column]
                        for direction, (s, normals) in split(z).items():
                            key = (task, direction, rule, level)
                            perf = compare(s[:normals].ravel(), s[normals:], cut)
                            signed = s[normals:].astype(float) - s[:normals].astype(
                                float
                            )
                            paired = signed.mean(0)
                            np.testing.assert_allclose(
                                paired.mean(), perf["gap"], atol=3e-6
                            )
                            obs.append(
                                dict(
                                    **ids,
                                    **dict(zip(INDEX, key)),
                                    bank=idx,
                                    n_background=n,
                                    cut=cut,
                                    **perf,
                                    g_mean=paired.mean(),
                                    g_median=np.median(paired),
                                    g_positive=(paired > 0).mean(),
                                    g_both_positive=(signed > 0).all(0).mean(),
                                    g_p05=np.quantile(paired, 0.05),
                                    g_p95=np.quantile(paired, 0.95),
                                )
                            )
                            variates[key].append(bootstrap(s, normals, weights[stream]))
    for name, rows in (
        ("responses", details),
        ("mechanism_strata", obs),
        ("controlled_banks", logs),
    ):
        pd.DataFrame(rows).to_csv(folder / (name + ".csv"), index=False)
    arrays = {"_".join(key): np.mean(rows, axis=0) for key, rows in variates.items()}
    np.savez(folder / "draws.npz", **arrays)
    from ..data import write

    elapsed = monotonic() - begin
    write(
        folder / "ready.json",
        dict(
            model=sha,
            meta=digest(strong / "done.json"),
            seconds=elapsed,
            draws=digest(folder / "draws.npz"),
        ),
    )
    return tag, round(elapsed, 2)


def ci(draws, estimate):
    np.testing.assert_allclose(draws[0], estimate, rtol=0, atol=1e-10)
    a, b = np.quantile(draws[1:], [0.025, 0.975])
    return dict(auc_lo=a, auc_hi=b)


def collect(specs):
    frames = defaultdict(list)
    samples = {}
    for kind, seed, arm, *_ in specs:
        f = CACHE / f"{kind}_{seed}_{arm}"
        for tag in ("responses", "mechanism_strata", "controlled_banks"):
            frames[tag].append(
                pd.read_csv(f / (tag + ".csv"), float_precision="round_trip")
            )
        with np.load(f / "draws.npz") as z:
            for key in z.files:
                samples[kind, seed, arm, key] = z[key]
    for name, rows in frames.items():
        frames[name] = pd.concat(rows, ignore_index=True)
        frames[name].to_csv(TABLES / (name + ".csv"), index=False)
    # The archived scorer computes the mean score gap in the bank dtype.
    # Restore it across the per-endpoint CSV cache before the stratum mean.
    raw = frames["mechanism_strata"].assign(gap=lambda x: x.gap.astype(np.float32))
    keys = ["kind", "seed", "arm", *INDEX]
    metrics = [*COLS, "g_mean", "g_positive", "g_both_positive"]
    levels_ = raw.groupby(keys)[metrics].mean()
    records = []
    contrasts = []
    intervals = []
    for dims, rows in raw.groupby(INDEX):
        key = "_".join(dims)
        keys = dict(zip(INDEX, dims))
        for kind, seeds in (("syn", [2025]), ("real", SEEDS)):
            pairs = list(PAIR)
            names = list(ARMS)
            if kind == "syn":
                names += ["Base", "Generic"]
                pairs.extend(
                    [
                        ("Interaction", "Base"),
                        ("Interaction", "Generic"),
                        ("Normal", "Base"),
                    ]
                )
            for seed in seeds:
                data = {}
                draws = {}
                for arm in names:
                    r = levels_.loc[(kind, seed, arm, *dims)]
                    data[arm] = r
                    draws[arm] = samples[kind, seed, arm, key]
                    records.append(
                        dict(
                            kind=kind,
                            seed=seed,
                            arm=arm,
                            **keys,
                            **r.to_dict(),
                            **ci(draws[arm], r.auc),
                        )
                    )
                for arm, ref in pairs:
                    m = data[arm] - data[ref]
                    contrasts.append(
                        dict(
                            kind=kind,
                            seed=seed,
                            comparison=arm + "-" + ref,
                            **keys,
                            **m.to_dict(),
                            **ci(draws[arm] - draws[ref], m.auc),
                        )
                    )
            for arm, ref in [(a, None) for a in names] + pairs:
                boot = np.mean(
                    [
                        samples[kind, s, arm, key]
                        - (samples[kind, s, ref, key] if ref else 0)
                        for s in seeds
                    ],
                    axis=0,
                )
                diffs = np.stack(
                    [
                        (
                            levels_.loc[(kind, s, arm, *dims)]
                            - (levels_.loc[(kind, s, ref, *dims)] if ref else 0)
                        ).to_numpy()
                        for s in seeds
                    ]
                )
                intervals.append(
                    dict(
                        kind=kind,
                        statistic=arm + "-" + ref if ref else arm,
                        seeds=len(seeds),
                        **keys,
                        **dict(zip(metrics, diffs.mean(0))),
                        **ci(boot, diffs.mean(0)[0]),
                        auc_seed_sd=diffs[:, 0].std(ddof=1)
                        if len(seeds) > 1
                        else np.nan,
                        auc_min=diffs[:, 0].min(),
                        auc_max=diffs[:, 0].max(),
                        wins=int((diffs[:, 0] > 0).sum()) if ref else np.nan,
                    )
                )
    absolute = pd.DataFrame(records)
    old = pd.read_csv(PREV / "mechanisms.csv")
    hist = (
        old.loc[old.representation == "Time"]
        .rename(columns={"objective": "arm"})
        .set_index(["arm", *INDEX])
        .sort_index()
    )
    check = (
        absolute.loc[absolute.kind.eq("syn") & absolute.arm.isin(["Base", "Generic"])]
        .set_index(["arm", *INDEX])
        .sort_index()
    )
    compare_cols = [*COLS, "auc_lo", "auc_hi"]
    assert hist.index.equals(check.index)
    np.testing.assert_allclose(
        hist[compare_cols], check[compare_cols], atol=1e-10, rtol=0
    )
    absolute.to_csv(TABLES / "mechanisms.csv", index=False)
    pd.DataFrame(contrasts).to_csv(TABLES / "mechanism_effects.csv", index=False)
    pd.DataFrame(intervals).to_csv(TABLES / "mechanism_summary.csv", index=False)


if __name__ == "__main__":
    import sys

    specs = series(ready="--ready" in sys.argv)
    pending = []
    for spec in specs:
        k, s, a, _, folder, sha = spec
        rec = CACHE / f"{k}_{s}_{a}" / "ready.json"
        if rec.exists():
            m = info(rec)
            assert (
                m["model"] == sha
                and m["meta"] == digest(folder / "done.json")
                and m["draws"] == digest(rec.with_name("draws.npz"))
            )
        else:
            pending.append(spec)
    if "--collect" not in sys.argv:
        with ProcessPoolExecutor(6) as pool:
            for tag, seconds in pool.map(evaluate, pending):
                print(tag, seconds, flush=True)
    if "--ready" not in sys.argv:
        assert len(specs) == 14
        collect(specs)
