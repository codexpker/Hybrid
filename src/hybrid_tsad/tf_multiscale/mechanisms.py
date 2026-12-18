"""Paired timing, weak, steps, sender loss and shift controls. CPU only."""

import multiprocessing as mp
import time
import numpy as np
import pandas as pd
from ..tf_balance.analysis import boot
from ..conditional_response.diagnostics import g
from ..conditional_response.mechanism_report import named, weighted_auc, summarize
from ..lag_masked.data import digest, write
from .model import ROOT, read
from .stats import contrasts, interval, rates, save


def one(i):
    model = NAMES[i]
    records = []
    swaps = []
    shifts = []
    draws = {}

    def pair(task, direction, level, p, w, k=-1, bank=-1):
        key = task, direction, level
        v = summarize(p, False)
        if task.startswith("timing"):
            dist = weighted_auc(p, w)
        else:
            dist = boot(p, w)[1:]
        draws.setdefault(key, []).append(np.r_[v["auc"], dist])
        lag, sig = g.STRATA[k] if k >= 0 else (0, 0)
        records.append(
            dict(
                model=model,
                task=task,
                direction=direction,
                level=level,
                lag=lag,
                sigma=sig,
                bank=bank,
                **v,
                **rates(*p, TH[model] if level == "system" else None),
            )
        )

    for k in range(6):
        for bank in range(3):
            t = DATA[f"t{k}_{bank}"][i].astype(float)
            edges = DATA[f"edges{k}_{bank}"]
            for j, level in enumerate(["system", "local"]):
                for name, p in named(t[:, :, j], "timing").items():
                    pair("timing", name, level, p, M[bank], k, bank)
                for direction, a, b in [("hEL", 1, 2), ("hLE", 0, 3)]:
                    assert np.array_equal(edges[a], edges[b])
                    before = t[b, :, j] - t[a, :, j]
                    after = t[b, :, j + 2] - t[a, :, j + 2]
                    v, hit, exact, *changed = edges[b]
                    if j == 1:
                        assert np.allclose(
                            before[~changed[-1]], after[~changed[-1]], atol=2e-6
                        )
                    effect = t[b, :, j] - t[b, :, j + 2]
                    swaps.append(
                        dict(
                            model=model,
                            level=level,
                            direction=direction,
                            valid=v.mean(),
                            hit=hit.mean(),
                            exact=exact.mean(),
                            **{
                                "changed" + str(n): u.mean()
                                for n, u in zip([4, 8, 16, 32], changed)
                            },
                            before=before.mean(),
                            after_both=after.mean(),
                            after_edit=(before - effect).mean(),
                            effect=effect.mean(),
                            absolute=abs(effect).mean(),
                        )
                    )
                    pair(
                        "timing_swap",
                        direction,
                        level,
                        (t[a, :, j + 2], t[b, :, j + 2]),
                        M[bank],
                        k,
                        bank,
                    )
        z = DATA[f"w{k}"][i].astype(float)
        for j, level in enumerate(["system", "local"]):
            for direction, p in named(z[:, :, j], "weak").items():
                pair("weak", direction, level, p, W[k], k)
    d = DATA["ctrl"][i].astype(float)
    for task, cells, items in [
        ("ramp", "NJRD", ["D-J", "R-J", "R-N", "D-N", "J-N"]),
        ("shift", "RJ", ["R-J"]),
        ("step", ["normal", "legal_step"], ["legal_step"]),
    ]:
        signs = [1, -1] if task != "step" else [0]
        sets = {c: np.stack([d[INDEX[task, c, s]] for s in signs]) for c in cells}
        for item in items:
            a, b = (
                (sets["normal"], sets["legal_step"])
                if task == "step"
                else (sets[item[-1]], sets[item[0]])
            )
            for j, level in enumerate(["system", "local", "driver"]):
                for sign, part in [("both", slice(None))] + (
                    [("positive", 0), ("negative", 1)] if len(signs) > 1 else []
                ):
                    p = a[part, ..., j], b[part, ..., j]
                    pair(task, item + "_" + sign, level, p, U)
                    records[-1].update(
                        win=(p[1] > p[0]).mean(),
                        both_up=(b[..., j] > a[..., j]).all(0).mean(),
                    )
            if task == "shift":
                for sign, x, y in zip(signs, b, a):
                    gap = x[:, 0] - y[:, 0]
                    m = np.maximum(x[:, 1:], y[:, 1:]).max(1, keepdims=True)
                    u, v = np.exp(x[:, 1:] - m), np.exp(y[:, 1:] - m)
                    assert abs(gap - np.log(u.sum(1) / v.sum(1))).max() < 3e-6
                    diff = u - v
                    rev = (gap < -3e-6) & (diff[:, 0] > 0)
                    shifts.append(
                        dict(
                            model=model,
                            sign=sign,
                            correct=(diff[:, 0] > 0).sum(),
                            reversed=rev.sum(),
                            sender_sufficient=(rev & (diff[:, :2].sum(1) < 0)).sum(),
                            receiver=diff[:, 0].mean(),
                            driver=diff[:, 1].mean(),
                            others=diff[:, 2:].sum(1).mean(),
                            gap=gap.mean(),
                        )
                    )
    print(model, flush=True)
    return records, swaps, shifts, {k: np.mean(v, 0) for k, v in draws.items()}


if __name__ == "__main__":
    start = time.monotonic()
    doc = read(ROOT / "controlled.json")
    NAMES = doc["names"]
    TH = read(ROOT / "frozen.json")["thresholds"]
    assert digest(ROOT / "controlled.npz") == doc["sha"]
    DATA = dict(np.load(ROOT / "controlled.npz"))
    labels = DATA["labels"]
    INDEX = {}
    for i, (position, sign, task, cell) in enumerate(labels):
        v = INDEX.setdefault((task, cell, int(sign)), [])
        assert len(v) == int(position)
        v.append(i)
    rng = np.random.default_rng(121804)

    def weights(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=1000)

    U = weights(256)
    W = [weights(1024) for _ in range(6)]
    M = (
        np.random.default_rng(121800)
        .multinomial(96, np.full(96, 1 / 96), size=(3, 1000))
        .astype(float)
    )
    with mp.get_context("fork").Pool(8) as pool:
        records, swaps, shifts, draws = zip(*pool.map(one, range(len(NAMES))))

    def df(t):
        return pd.DataFrame([r for rows in t for r in rows])

    keys = ["task", "direction", "level"]
    d = df(records)
    save("strata", d[d.bank.ge(0) | d.lag.gt(0)])
    save(
        "swap",
        df(swaps).groupby(["model", "level", "direction"], as_index=False).mean(),
    )
    assert df(shifts).loc[lambda t: t.model == "T0.raw"].reversed.sum() == 207
    save("reversal", df(shifts))
    summary = (
        d.drop(columns=["lag", "sigma", "bank"])
        .groupby(["model", *keys], as_index=False)
        .mean()
    )
    by = dict(zip(NAMES, draws))
    rows = []
    for key in draws[0]:
        for a, b in [(m, None) for m in NAMES] + contrasts():
            if b and b not in by:
                continue
            z = by[a][key] - (by[b][key] if b else 0)
            rows.append(
                dict(
                    zip(keys, key),
                    model=a,
                    reference=b or "",
                    delta=z[0],
                    **interval(z[1:]),
                )
            )
    bounds = pd.DataFrame(rows)
    save("mechanism_delta", bounds[bounds.reference != ""])
    base = summary.merge(
        bounds[bounds.reference == ""], on=["model", *keys], validate="one_to_one"
    )
    assert len(base) == len(summary) and abs(base.auc - base.delta).max() < 1e-9
    save("mechanisms", base.drop(columns=["reference", "delta"]))
    write(ROOT / "mechanisms.json", dict(seconds=time.monotonic() - start))
