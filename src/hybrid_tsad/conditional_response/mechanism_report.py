"""Paired banks. Sampling unit is a full background, shared across strata and arms."""

import json
import numpy as np
import pandas as pd
from ..lag_masked.data import digest
from ..lag_masked.time_visibility.ledger import named, summarize
from .train import ROOT, P

OUT = ROOT / "release"
MODES = ("P", "T", "TF")
PAIRS = (("T", "P"), ("TF", "T"), ("TF", "P"))
NBOOT = 1000
CELLS = ["EE", "LL", "EL", "LE"]


def save(name, df):
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(df).to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g")


def data(mode, job):
    p = ROOT / mode / (job + ".csv")
    assert json.loads(p.with_suffix(".json").read_text())["sha"] == digest(p)
    return pd.read_csv(p)


def matrix(df, col, cells):
    return df.pivot(index="cell", columns="position", values=col).loc[cells].to_numpy()


def intervals(x):
    return np.percentile(x, [2.5, 97.5])


def weighted_auc(pair, w):
    # The same multiplicity applies to all four cells at a background.
    neg, pos = [v.reshape(-1, w.shape[1]) for v in pair]
    kernel = np.zeros((w.shape[1], w.shape[1]))
    for a in neg:
        for b in pos:
            kernel += (a[:, None] < b) + 0.5 * (a[:, None] == b)
    return ((w @ kernel) * w).sum(1) / (len(pos) * len(neg) * w.shape[1] ** 2)


def timing(x, *, save=save, pairs_to_compare=PAIRS, swap_modes=("TF",)):
    rng = np.random.default_rng(121800)
    mult = rng.multinomial(96, np.ones(96) / 96, size=(3, NBOOT)).astype(float)
    bycell = []
    records = []
    boot = {}
    swaps = []
    wins = []
    for (mode, bank, lag, sig), frame in x[x.bank >= 0].groupby(
        ["mode", "bank", "lag", "sigma"]
    ):
        key = dict(mode=mode, bank=bank, lag=lag, sigma=sig)
        assert len(frame) == 384
        for level in ("local", "system"):
            s = matrix(frame, level, CELLS)
            for name, value in zip(CELLS, s):
                bycell.append(
                    dict(
                        **key,
                        level=level,
                        cell=name,
                        mean=value.mean(),
                        sd=value.std(ddof=1),
                    )
                )
            pairs = named(s, "timing")
            for name, pair in pairs.items():
                stats = summarize(pair, True)
                records.append(dict(**key, level=level, direction=name, **stats))
                bs = weighted_auc(pair, mult[bank])
                boot.setdefault((level, name, mode), []).append(bs)
            for family in ("h", "g"):
                gaps = [
                    pairs[family + d][1] - pairs[family + d][0] for d in ("EL", "LE")
                ]
                wins.append(
                    dict(
                        **key,
                        level=level,
                        family=family,
                        both_up=((gaps[0] > 0) & (gaps[1] > 0)).mean(),
                        EL_gap=gaps[0].mean(),
                        LE_gap=gaps[1].mean(),
                    )
                )
            if mode not in swap_modes or level != "local":
                continue
            # Hold the two receiver waveforms fixed in each h comparison.
            for name, ctrl, edit in [("hEL", 1, 2), ("hLE", 0, 3)]:
                normal, abnormal = [
                    frame[frame.cell == CELLS[j]].sort_values("position")
                    for j in [ctrl, edit]
                ]
                before = s[edit] - s[ctrl]
                treated = abnormal.swap.to_numpy()
                reference = normal.swap.to_numpy()
                changed = abnormal.changed32.to_numpy(bool)
                hit = abnormal.hit_sender.to_numpy(bool)
                exact = hit & abnormal.hit_lag.to_numpy(bool)
                for k in ["valid", "hit_sender", "hit_lag", "changed32"]:
                    assert np.array_equal(abnormal[k], normal[k])
                assert np.allclose(
                    before[~changed], (treated - reference)[~changed], atol=1e-6
                )
                swaps.append(
                    dict(
                        **({"mode": mode} if len(swap_modes) > 1 else {}),
                        bank=bank,
                        lag=lag,
                        sigma=sig,
                        direction=name,
                        n=len(hit),
                        valid=abnormal.valid.mean(),
                        sender=hit.mean(),
                        exact=exact.mean(),
                        **{
                            "changed" + str(n): abnormal["changed" + str(n)].mean()
                            for n in (4, 8, 16, 32)
                        },
                        before=before.mean(),
                        after_both=(treated - reference).mean(),
                        after_edit_only=(treated - s[ctrl]).mean(),
                        edit_effect=(s[edit] - treated).mean(),
                        edit_abs_effect=np.abs(s[edit] - treated).mean(),
                        changed_count=changed.sum(),
                        changed_effect_sum=(s[edit] - treated)[changed].sum(),
                        hit_count=exact.sum(),
                        hit_effect_sum=(s[edit] - treated)[exact].sum(),
                    )
                )
    save("quartet_cells", bycell)
    save("timing_strata", records)
    save("paired_strata", wins)
    save("swap_strata", swaps)
    keys = ["mode", "direction"] if len(swap_modes) > 1 else ["direction"]
    edges = pd.DataFrame(swaps).groupby(keys).mean(numeric_only=True)
    edges["n"] = pd.DataFrame(swaps).groupby(keys).n.sum()
    edges["when_changed"] = edges.changed_effect_sum / edges.changed_count
    edges["when_hit"] = edges.hit_effect_sum / edges.hit_count
    save(
        "intervention",
        edges.drop(
            columns=[
                "lag",
                "sigma",
                "bank",
                "changed_count",
                "changed_effect_sum",
                "hit_count",
                "hit_effect_sum",
            ]
        ).reset_index(),
    )
    save(
        "cells",
        pd.DataFrame(bycell)
        .groupby(["mode", "level", "cell"], as_index=False)["mean"]
        .mean(),
    )
    save(
        "paired",
        pd.DataFrame(wins)
        .groupby(["mode", "level", "family"], as_index=False)[
            ["EL_gap", "LE_gap", "both_up"]
        ]
        .mean(),
    )
    df = pd.DataFrame(records)
    assert len(df) == 180 * x["mode"].nunique()
    main = df.groupby(["level", "direction", "mode"])[["auc", "ap", "gap"]].mean()
    dist = {k: np.mean(v, axis=0) for k, v in boot.items()}
    main[["lo", "hi"]] = np.array([intervals(dist[k]) for k in main.index])
    save("timing", main.reset_index())
    rows = []
    for (level, name), g in main.groupby(level=[0, 1]):
        for a, b in pairs_to_compare:
            i, j = (level, name, a), (level, name, b)
            lo, hi = intervals(dist[i] - dist[j])
            rows.append(
                dict(
                    level=level,
                    direction=name,
                    pair=a + "-" + b,
                    delta=main.loc[i, "auc"] - main.loc[j, "auc"],
                    lo=lo,
                    hi=hi,
                )
            )
    save("timing_delta", rows)
    return df


def weak(x, *, save=save):
    rows = []
    for (mode, lag, sig), g in x[x.bank == -1].groupby(["mode", "lag", "sigma"]):
        assert len(g) == 3072
        for level in ("local", "system"):
            a = matrix(g, level, ["0", "1", "-1"])
            for name, pair in named(a, "weak").items():
                rows.append(
                    dict(
                        mode=mode,
                        level=level,
                        lag=lag,
                        sigma=sig,
                        direction=name,
                        **summarize(pair, False),
                    )
                )
    df = pd.DataFrame(rows)
    save("weak_strata", df)
    group = ["mode", "level", "direction"]
    save("weak", df.groupby(group, as_index=False)[["auc", "ap", "gap"]].mean())
    save(
        "weak_noise",
        df.groupby(group + ["sigma"], as_index=False)[["auc", "ap", "gap"]].mean(),
    )
    return df.assign(bank=0)


def holdout(*, modes=MODES, data=data, save=save):
    results = []
    shifts = []
    cross = []
    for mode in modes:
        d = data(mode, "holdout")
        for domain, g in d.groupby("domain"):
            for level in ["local", "system"]:
                t = g.pivot(index="kind", columns="position", values=level)
                assert t.shape[1] == 256 and not t.isna().any().any()
                for kind in ["start", "prefix", "full", "weak", "recovery"] + (
                    ["legal_step", "EE", "LL", "early", "late"]
                    if domain == "synthetic"
                    else []
                ):
                    a = t.loc[{"early": "LL", "late": "EE"}.get(kind, "normal")].values
                    b = t.loc[kind].values
                    results.append(
                        dict(
                            mode=mode,
                            domain=domain,
                            level=level,
                            kind=kind,
                            win=(b > a).mean(),
                            **summarize((a, b), False),
                        )
                    )
                    for dom, h in d[d.kind == "normal"].groupby("domain"):
                        cross.append(
                            dict(
                                mode=mode,
                                domain=domain,
                                level=level,
                                kind=kind,
                                negative=dom,
                                auc=summarize((h[level].values, b), False)["auc"],
                            )
                        )
                if domain != "synthetic":
                    continue
                s = t.loc[["EE", "LL", "late", "early"]].values
                results.append(
                    dict(
                        mode=mode,
                        domain=domain,
                        level=level,
                        kind="timing",
                        **summarize((s[:2], s[2:]), True),
                    )
                )
                a = t.loc[["joint_positive", "joint_negative"]].values
                b = t.loc[["alone_positive", "alone_negative"]].values
                for name, j in [
                    ("positive", 0),
                    ("negative", 1),
                    ("pooled", slice(None)),
                ]:
                    gap = (b - a)[j]
                    group_gap = gap if gap.ndim == 1 else gap.mean(0)
                    rng = np.random.default_rng(121801)
                    lo, hi = intervals(rng.choice(group_gap, (NBOOT, 256)).mean(1))
                    shifts.append(
                        dict(
                            mode=mode,
                            level=level,
                            sign=name,
                            win=(gap > 0).mean(),
                            both_signs_up=((b > a).all(0)).mean(),
                            lo_gap=lo,
                            hi_gap=hi,
                            **summarize((a[j], b[j]), True),
                        )
                    )
    save("source", results)
    save("source_cross", cross)
    save("shifts", shifts)


def run():
    x = pd.concat([data(m, "mechanism").assign(mode=m) for m in MODES])
    t = timing(x)
    w = weak(x)
    matched = pd.concat([t.assign(kind="timing"), w.assign(kind="weak")])
    keys = ["level", "direction", "kind", "bank", "sigma", "lag"]
    prior = pd.read_csv(P / "mechanisms.csv").set_index(keys).auc.sort_index()
    current = matched[matched["mode"] == "P"].set_index(keys).auc.sort_index()
    assert len(current) == 216 and current.index.equals(prior.index)
    print("P maximum bank AUC error", abs(current - prior).max())
    assert abs(current - prior).max() < 0.001
    holdout()


if __name__ == "__main__":
    run()
