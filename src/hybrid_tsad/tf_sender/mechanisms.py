"""Matched background bootstrap and exact channel accounting. No public labels."""

import time
import numpy as np
import pandas as pd
from ..tf_balance.analysis import boot
from ..conditional_response import mechanism_report as old
from ..lag_masked.data import digest, write
from .train import ROOT, read
from .campaign import NEW

OUT = ROOT / "release"
MODES = ("TF", *NEW)
PAIRS = (("F", "TF"), ("F", "H"), ("H", "TF"), ("F", "F-ref"))


def save(name, df):
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(df).to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")


def data(m, job):
    if m == "TF" and job != "controlled":
        return old.data(m, job)
    p = ROOT / m / (job + ".csv")
    assert read(p.with_suffix(".json"))["sha"] == digest(p)
    return pd.read_csv(p)


def decompose(all_rows):
    records = []
    base = {}
    for mode in MODES:
        df = all_rows[mode]
        for sign, g in df[df.task == "shift"].groupby("sign"):
            a, b = [g[g.cell == c].sort_values("position") for c in "RJ"]
            cols = [f"l{k}" for k in range(8)]
            x, y = a[cols].values, b[cols].values
            mx = np.maximum(x, y).max(1, keepdims=True)
            u, v = np.exp(x - mx), np.exp(y - mx)
            d = u - v
            gap = a.system.values - b.system.values
            assert np.max(abs(np.log(u.sum(1) / v.sum(1)) - gap)) < 3e-6
            tie = abs(gap) <= 3e-6
            assert (tie | (np.sign(gap) == np.sign(d.sum(1)))).all()
            positive = d[:, 0] > 0
            rev = (gap < 0) & ~tie & positive
            if mode == "TF":
                base[sign] = rev
            prev = base[sign]
            records.append(
                dict(
                    mode=mode,
                    sign=sign,
                    n=len(gap),
                    correct=positive.sum(),
                    lost=(~positive).sum(),
                    ties=tie.sum(),
                    reversed=rev.sum(),
                    sender_sufficient=(rev & (d[:, 0] + d[:, 1] < 0)).sum(),
                    repaired=(prev & positive & (gap > 3e-6)).sum(),
                    new=(~prev & rev).sum(),
                    lost_on_prior=(prev & ~positive).sum(),
                    receiver=d[:, 0].mean(),
                    driver=d[:, 1].mean(),
                    others=d[:, 2:].sum(1).mean(),
                    system=gap.mean(),
                )
            )
    assert sum(v.sum() for v in base.values()) == 207
    save("attribution", records)
    save(
        "edges",
        all_rows["TF"]
        .groupby(["task", "sign", "cell"], as_index=False)[["hit", "exact", "usable"]]
        .mean(),
    )


def paired(all_rows, x):
    rng = np.random.default_rng(121804)

    def weights(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=1000)

    w = weights(256)
    weak = {
        (lag, sig): weights(1024)
        for lag, sig in x[["lag", "sigma"]].drop_duplicates().values
    }
    records = []
    draws = {}
    for m, df in all_rows.items():
        for task, g in df.groupby("task"):
            pairs = ["R-J"] if task == "shift" else ["D-J", "R-J", "R-N", "D-N"]
            for level in ("local", "driver", "system"):
                t = g.pivot(index=["cell", "sign"], columns="position", values=level)

                def get(c):
                    return t.loc[c].loc[[1, -1]].values

                for key in pairs:
                    a, b = get(key[-1]), get(key[0])
                    for sign, j in (
                        ("positive", 0),
                        ("negative", 1),
                        ("both", slice(None)),
                    ):
                        p = a[j], b[j]
                        z = boot(p, w)
                        draws[task, key, level, sign, m] = z
                        records.append(
                            dict(
                                mode=m,
                                task=task,
                                comparison=key,
                                level=level,
                                sign=sign,
                                win=(p[1] > p[0]).mean(),
                                both_up=(b > a).all(0).mean(),
                                **old.summarize(p, False),
                            )
                        )
        h = data(m, "holdout")
        for level in ("local", "system"):
            for domain, g in h.groupby("domain"):
                tab = g.pivot(index="kind", columns="position", values=level)
                for k in ["start", "prefix", "full", "recovery"] + (
                    ["legal_step"] if domain == "synthetic" else []
                ):
                    draws[domain, k, level, "both", m] = boot(
                        (tab.loc["normal"].values, tab.loc[k].values), w
                    )
            for (lag, sig), g in x[(x["mode"] == m) & (x.bank < 0)].groupby(
                ["lag", "sigma"]
            ):
                for direction, p in old.named(
                    old.matrix(g, level, ["0", "1", "-1"]), "weak"
                ).items():
                    k = "weak", "0.35x8", level, direction, m
                    draws[k] = draws.get(k, 0) + boot(p, weak[lag, sig]) / 6
    save("controlled", records)
    out = []
    for key in sorted({k[:-1] for k in draws}):
        for m, b in [(m, None) for m in MODES] + list(PAIRS):
            z = draws[*key, m]
            if b:
                z = z - draws[*key, b]
            lo, hi = old.intervals(z[1:])
            out.append(
                dict(
                    task=key[0],
                    comparison=key[1],
                    level=key[2],
                    direction=key[3],
                    contrast=m if not b else m + "-" + b,
                    auc_or_delta=z[0],
                    lo=lo,
                    hi=hi,
                )
            )
    save("controlled_ci", out)


if __name__ == "__main__":
    start = time.monotonic()
    x = pd.concat([data(m, "mechanism").assign(mode=m) for m in MODES])
    t = old.timing(x, save=save, pairs_to_compare=PAIRS, swap_modes=MODES)
    save(
        "timing_noise",
        t.groupby(["mode", "level", "direction", "sigma"], as_index=False)[
            ["auc", "ap", "gap"]
        ].mean(),
    )
    old.weak(x, save=save)
    old.holdout(modes=MODES, save=save, data=data)
    d = {m: data(m, "controlled") for m in MODES}
    decompose(d)
    paired(d, x)
    write(OUT / "mechanisms.json", dict(seconds=time.monotonic() - start))
    print("done")
