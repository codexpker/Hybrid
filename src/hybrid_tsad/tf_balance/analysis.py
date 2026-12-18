"""Paired analysis without target labels. P and TF retain their original scores."""

import json
import time
import numpy as np
import pandas as pd
from ..conditional_response import mechanism_report as old
from ..lag_masked.data import digest, write
from .train import ROOT

OUT = ROOT / "release"
MODES = ("P", "TF", "R", "B", "C")
PAIRS = (("C", "B"), ("B", "R"), ("C", "R"), ("C", "TF"), ("C", "P"))


def save(name, df):
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(df).to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g")


def data(m, job):
    if m in ("P", "TF") and job in ("holdout", "mechanism"):
        return old.data(m, job)
    p = ROOT / m / (job + ".csv")
    assert digest(p) == json.loads(p.with_suffix(".json").read_text())["sha"]
    return pd.read_csv(p)


def decomposition():
    rows = []
    for m in MODES:
        f = data(m, "channels")
        h = data(m, "holdout")
        for sign, g in f.groupby("sign"):
            for kind in ["alone", "joint"]:
                np.testing.assert_allclose(
                    g[kind], h[h.kind == kind + "_" + sign].system, atol=1e-6
                )
            assert np.all(
                g.tie | (np.sign(g.driver + g.receiver + g.others) == np.sign(g.gap))
            )
            eligible = g.local > 0
            rev = g[eligible & (g.gap < 0) & ~g.tie]
            d = (rev.driver + rev.receiver) < 0
            o = (rev.others + rev.receiver) < 0
            rows.append(
                dict(
                    mode=m,
                    sign=sign,
                    n=len(g),
                    ties=g.tie.sum(),
                    positive=eligible.sum(),
                    reversed=len(rev),
                    per_all=len(rev) / len(g),
                    per_positive=len(rev) / max(1, eligible.sum()),
                    driver_only=(d & ~o).sum(),
                    others_only=(o & ~d).sum(),
                    either=(o & d).sum(),
                    joint_required=(~o & ~d).sum(),
                    **{
                        prefix + col: frame[col].mean()
                        for prefix, frame in [("", g), ("reversed_", rev)]
                        for col in ["driver", "receiver", "others", "gap"]
                    },
                )
            )
    save("attribution", rows)


def boot(pair, w):
    # Count weighted negatives below each positive, with half credit for ties.
    pair = tuple(np.asarray(v) for v in pair)
    a, b = [v.ravel() for v in pair]
    n = w.shape[1]
    order = a.argsort()
    i, j = [np.searchsorted(a[order], b, side=side) for side in ["left", "right"]]

    def calc(m):
        prefix = np.pad(m[:, order % n].cumsum(1), ((0, 0), (1, 0)))
        return ((prefix[:, i] + prefix[:, j]) * m[:, np.arange(len(b)) % n]).sum(1) / (
            2 * len(a) * len(b)
        )

    value = calc(np.ones((1, n)))[0]
    assert abs(value - old.summarize(pair, False)["auc"]) < 1e-10
    return np.r_[value, calc(w)]


def matched(x):
    rng = np.random.default_rng(121803)

    def weights(n):
        return rng.multinomial(n, np.ones(n) / n, size=old.NBOOT)

    w = weights(256)
    weak = {
        (lag, sig): weights(1024)
        for lag, sig in x[["lag", "sigma"]].drop_duplicates().values
    }
    stats = {}
    ramps = []
    for m in MODES:
        h = data(m, "holdout")
        f = data(m, "ramp")
        for level in ("local", "system"):
            for domain, g in h.groupby("domain"):
                t = g.pivot(index="kind", columns="position", values=level)
                for kind in (
                    ["legal_step"]
                    if domain == "synthetic"
                    else ["start", "prefix", "full", "recovery"]
                ):
                    stats[(domain, level, kind, m)] = boot(
                        (t.loc["normal"], t.loc[kind]), w
                    )
                if domain == "synthetic":
                    a = t.loc[["joint_positive", "joint_negative"]].values
                    b = t.loc[["alone_positive", "alone_negative"]].values
                    for sign, k in [
                        ("positive", 0),
                        ("negative", 1),
                        ("both", slice(None)),
                    ]:
                        stats[("shift", level, sign, m)] = boot((a[k], b[k]), w)
            r = np.stack(
                [old.matrix(f[f.sign == s], level, list("NJRD")) for s in [1, -1]],
                axis=1,
            )
            for key, (a, b) in {
                "R-J": (r[1], r[2]),
                "D-N": (r[0], r[3]),
                "R-N": (r[0], r[2]),
                "D-J": (r[1], r[3]),
                "all": (r[:2], r[2:]),
            }.items():

                def flat(z):
                    return z.reshape(-1, 2, 256)

                for sign, j in [
                    ("positive", 0),
                    ("negative", 1),
                    ("both", slice(None)),
                ]:
                    p = (flat(a)[:, j], flat(b)[:, j])
                    ramps.append(
                        dict(
                            mode=m,
                            level=level,
                            comparison=key,
                            sign=sign,
                            win=(p[1] > p[0]).mean(),
                            both_signs_up=(flat(b) > flat(a)).all(1).mean(),
                            **old.summarize(p, False),
                        )
                    )
                    stats[("ramp_" + key, level, sign, m)] = boot(p, w)
            for (lag, sig), frame in x[(x["mode"] == m) & (x.bank < 0)].groupby(
                ["lag", "sigma"]
            ):
                matrix = old.matrix(frame, level, ["0", "1", "-1"])
                for name, p in old.named(matrix, "weak").items():
                    z = boot(p, weak[lag, sig])
                    for label, count in [("weak", 6), ("weak_" + str(sig), 3)]:
                        k = label, level, name, m
                        stats[k] = stats.get(k, 0) + z / count
    save("ramp", ramps)
    rows = []
    for task, level, direction in sorted({key[:3] for key in stats}):

        def get(m):
            return stats[task, level, direction, m]

        for a, b in [(m, None) for m in MODES] + list(PAIRS):
            z = get(a) if b is None else get(a) - get(b)
            lo, hi = old.intervals(z[1:])
            rows.append(
                dict(
                    task=task,
                    level=level,
                    direction=direction,
                    contrast=a if b is None else a + "-" + b,
                    auc_or_delta=z[0],
                    lo=lo,
                    hi=hi,
                )
            )
    save("paired_auc", rows)


def run():
    start = time.monotonic()
    x = pd.concat([data(m, "mechanism").assign(mode=m) for m in MODES])
    timing = old.timing(x, save=save, pairs_to_compare=PAIRS, swap_modes=MODES[1:])
    save(
        "timing_noise",
        timing.groupby(["mode", "level", "direction", "sigma"], as_index=False)[
            ["auc", "ap", "gap"]
        ].mean(),
    )
    old.weak(x, save=save)
    old.holdout(modes=MODES, data=data, save=save)
    decomposition()
    matched(x)
    write(OUT / "analysis.json", dict(seconds=time.monotonic() - start))
    print("analysis done", time.monotonic() - start)


if __name__ == "__main__":
    run()
