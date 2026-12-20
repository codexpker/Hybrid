"""Pairing units are entire triplets. All cuts are strict, including ties."""

import numpy as np
import pandas as pd
from .freeze import OUT, ALL, MODELS, p, real

MAIN = "2026-27"
METRICS = ["auc", "tpr", "fpr", "win", "tie"]
PAIRS = ALL[1:]


def save(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.17g")
    return frame


def avg(a, axis=0):
    good = np.isfinite(a)
    return np.nansum(a, axis) / np.where(good.sum(axis), good.sum(axis), np.nan)


def summary(df, keys, cols):
    return df.groupby(keys, as_index=False)[cols].mean()


def merge(df, keys, cols):
    return pd.concat(
        [df, summary(df[df.seed.isin(["2026", "2027"])], keys, cols).assign(seed=MAIN)],
        ignore_index=True,
    )


def weighted(x, w):
    # sorted negative CDF, reused for both directions. v has shape draws x backgrounds.
    a = x[:, 0]
    b = x[:, 1:].T
    ind = a.argsort()
    v = np.cumsum(w[:, ind], axis=1, dtype=np.int32)
    n = v[:, -1]
    den = np.where(n, n, np.nan)
    ordered = a[ind]
    left, right = (ordered.searchsorted(b, side=s) for s in ("left", "right"))
    c = np.column_stack([np.zeros(len(w), np.int32), v])
    idx = (v <= (n - 1 - n // 20)[:, None]).sum(1)
    cut = ordered[idx.clip(max=len(a) - 1)]
    fpr = (n - c[np.arange(len(w)), ordered.searchsorted(cut, side="right")]) / den
    out = []
    for j, z in enumerate(b):
        auc = ((c[:, left[j]] + c[:, right[j]]) * w).sum(1) * 0.5 / den**2
        tpr = ((z > cut[:, None]) * w).sum(1) / den
        win = w @ ((z > a) + 0.5 * (z == a)) / den
        tie = w @ (z == a).astype(float) / den
        m = np.stack((auc, tpr, fpr, win, tie), 1)
        m[n < 20, 1:3] = np.nan
        out.append(m)
    return dict(positive=out[0], negative=out[1], both=(out[0] + out[1]) * 0.5)


def effects(base, mat, rows):
    for other in PAIRS:
        x = mat["W"] - mat[other]
        for i, key in enumerate(METRICS[:4]):
            valid = x[1:, i]
            valid = valid[np.isfinite(valid)]
            low, high = (
                np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
            )
            rows.append(
                dict(
                    **base,
                    contrast="W-" + other,
                    metric=key,
                    estimate=x[0, i],
                    low=low,
                    high=high,
                    valid=len(valid),
                )
            )


def panel(base, items, w, rows):
    boot = {}
    for model, values in items.items():
        part = []
        for seed, s in values.items():
            scores = weighted(s, w)
            for sign, mat in scores.items():
                rows.append(
                    dict(
                        **base,
                        seed=str(seed),
                        model=model,
                        direction=sign,
                        n=len(s),
                        **dict(zip(METRICS, mat[0])),
                    )
                )
            if seed != 2025:
                part.append(scores)
        boot[model] = {
            sign: np.mean([o[sign] for o in part], axis=0) for sign in part[0]
        }
        if len(part) > 1:
            for sign, mat in boot[model].items():
                rows.append(
                    dict(
                        **base,
                        seed=MAIN,
                        model=model,
                        direction=sign,
                        n=len(s),
                        **dict(zip(METRICS, mat[0])),
                    )
                )
    return {n: v["both"] for n, v in boot.items()}


def items(weak, full):
    return {
        **{
            m: {"shared": weak[:, :, i]}
            for i, m in enumerate(["W", "W1", "local_W", "local_W1"][: weak.shape[-1]])
        },
        **{m: {k: x[:, :, i] for k, x in full.items()} for i, m in enumerate(MODELS)},
    }


def ideal(a):
    rng = np.random.default_rng(121804)

    def draw(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=1000)

    draw(256)
    for _ in range(6):
        draw(1024)
    rows, eff, boot = [], [], []
    for i in range(6):
        w = np.vstack([np.ones(2048), draw(2048)]).astype(np.int32)
        vals = items(
            a[f"a{i}"].transpose(1, 0, 2),
            {k: a[f"a{i}_{k}"].transpose(1, 0, 2) for k in p.SEEDS},
        )
        d = panel(
            dict(stratum=i, lag=[4, 8, 16][i // 2], sigma=[0.04, 0.4][i % 2]),
            vals,
            w,
            rows,
        )
        boot.append(d)
        effects(dict(stratum=str(i)), d, eff)
    effects(
        dict(stratum="equal"), {k: np.mean([d[k] for d in boot], 0) for k in ALL}, eff
    )
    raw = save("A_strata", rows)
    save("A_effect", eff)
    save("A_mean", summary(raw, ["model", "seed", "direction"], METRICS))


def coverage(t, m):
    columns = ["type", "edge", "observed", "variance", "error"]
    a = dict(
        total=len(m),
        channels=m[:, 1].sum(),
        eligible=m[:, 6].sum(),
        floored=m[:, 7].sum(),
        selected_floor=(m[:, 9] > m[:, 10]).sum(),
    )
    for j, name in enumerate(columns, 2):
        a["excluded_" + name] = (m[:, j - 1] - m[:, j]).sum()
        a["failed_" + name] = ((m[:, j - 1] > 0) & (m[:, j] == 0)).sum()
    a["usable"] = (m[:, 8] >= 0).sum()
    a["screen"] = "dictionary" if real.domain(t) in ("SKAB", "SWAT") else "prefix16"
    assert a["usable"] + sum(a["failed_" + n] for n in columns) == len(m)
    return a


def injected(a, pred, clean):
    rows, eff, cover = [], [], []
    boot = {}
    for t, r in real.axis(2025, "public").items():
        m = a["m" + t]
        d = real.domain(t)
        file = r["file"]
        info = dict(domain=d, file=file, record=t)
        count = coverage(t, m)
        ok = m[:, 8] >= 0
        m = m[ok]
        clear = clean[t][ok]
        high = np.abs(m[:, 11]) >= 0.5
        cover.append(
            dict(
                **info,
                **count,
                clean=clear.sum(),
                high=high.sum(),
                clean_high=(high & clear).sum(),
            )
        )
        if not len(m):
            continue
        weak = a["s" + t]
        data = {k: pred[k][t] for k in p.SEEDS}
        single = d in ("PSM", "SWAT")
        if single:
            blocks = ((m[:, 0] - (r["lo"] - 420)) // 1024).astype(int)
            w = real.counts((r["hi"] - (r["lo"] - 420) + 1023) // 1024, 91219101)[
                :, blocks
            ]
        else:
            w = np.ones((1, len(m)), np.int32)
        for subset, mask in [("mixed", np.ones_like(clear)), ("normal", clear)]:
            for level, g in [
                ("all", mask),
                ("high", mask & high),
                ("low", mask & ~high),
            ]:
                if not g.any():
                    continue
                base = dict(subset=subset, level=level)
                b = panel(
                    dict(**info, **base),
                    items(weak[g], {k: s[g] for k, s in data.items()}),
                    w[:, g],
                    rows,
                )
                if single:
                    effects(dict(domain=d, **base), b, eff)
                else:
                    boot.setdefault((d, subset, level), {}).setdefault(file, []).append(
                        b
                    )
    cov = save("B_coverage", cover)
    for (d, subset, level), fs in boot.items():
        names = sorted(cov.loc[cov.domain == d, "file"].unique())
        w = real.counts(len(names), 91219102 + (d == "SKAB"))

        def aggregate(key):
            x = np.stack(
                [
                    avg(np.stack([o[key][0] for o in fs[f]]))
                    if f in fs
                    else np.full(len(METRICS), np.nan)
                    for f in names
                ]
            )
            n = w @ np.isfinite(x).astype(float)
            return w @ np.nan_to_num(x) / np.where(n, n, np.nan)

        effects(
            dict(domain=d, subset=subset, level=level),
            {m: aggregate(m) for m in ALL},
            eff,
        )
    save("B_effect", eff)
    raw = save("B_records", rows)
    keys = ["domain", "subset", "level", "seed", "model", "direction"]
    f = summary(raw, keys + ["file"], METRICS)
    save("B_files", f)
    domain = summary(f, keys, METRICS)
    sizes = f.groupby(keys, as_index=False).agg(
        files=("file", "size"), files_at5=("tpr", "count")
    )
    counts = raw.groupby(keys, as_index=False).agg(
        n=("n", "sum"), records=("record", "size"), records_at5=("tpr", "count")
    )
    save("B_injected", domain.merge(sizes).merge(counts))
    main = f[(f.seed.isin([MAIN, "shared"])) & (f.direction == "both")]
    piv = main.pivot(
        index=["domain", "subset", "level", "file"], columns="model", values=METRICS[:4]
    )
    save(
        "B_file_delta",
        pd.DataFrame(
            {
                key + "_W-" + m: piv[key, "W"] - piv[key, m]
                for key in METRICS[:4]
                for m in PAIRS
            }
        ).reset_index(),
    )
