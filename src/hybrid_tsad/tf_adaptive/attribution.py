"""Post-seal analysis, never read by an endpoint. Use every within-record fault/normal pair."""

import time
import numpy as np
import multiprocessing as mp
from scipy.stats import rankdata
from .plan import C, T, D, ORDER, ROWS, STATES, SEEDS, ROOT, OUT, read, write
from .real import events, axis, gate, data, domain, save, cutoffs

A = "Adaptive.off"
SCORES = [
    C,
    "Z0",
    D,
    A,
    T,
    "Global.off",
    "Global.11",
    "Fixed.off",
    "Fixed.11",
    "eo",
    "ej",
]
DETAIL = [p + r for p in ("a.", "part.") for r in ORDER] + [
    "coverage",
    "available",
    "relation",
    "delta." + T,
    "raw." + T,
]
KEYS = list(
    dict.fromkeys(
        STATES
        + SCORES
        + DETAIL
        + [p + n for p in ("delta.", "raw.") for n in STATES if not n.endswith("off")]
        + ORDER
        + ["R", "W", "X"]
    )
)


def stable(y, h, x, b):
    # h_pos > h_neg+2b and reverse. Extremum on the prefix certifies every protected pair.
    idx = np.argsort(h[~y])
    u = h[~y][idx]
    count = 0
    for sign in (1, -1):
        sl = slice(None, None, sign)
        n = np.searchsorted(sign * u[sl], sign * h[y] - 2 * b, side="left")
        count += int(n.sum())
        for v in x:
            largest = np.r_[-np.inf, np.maximum.accumulate(sign * v[~y][idx][sl])]
            assert (sign * v[y] >= largest[n]).all()
    return count


def one(item):
    k, task = item
    file, lo, y, clean, m = data(k, "public", task, KEYS)
    base = dict(seed=k, domain=domain(task), task=task, file=file)
    v = dict(zip(KEYS, m.T))
    b = float(np.float32(read(ROOT / f"cache/{k}/H0/done.json")["stats"]["b"]))
    phases = []
    caps = []
    hist = []
    if not (y.any() and (~y).any()):
        return phases, caps, hist
    for row in ROWS:
        h = v[row + ".off"]
        n = stable(y, h, [v[row + ".01"], v[row + ".11"]], b)
        total = int(y.sum() * (~y).sum())
        for flag in ("00", "10", "01", "11"):
            name = row + "." + flag
            r = v["raw." + name]
            d = v["delta." + name]
            if flag[-1] == "1":
                assert abs(d).max() <= b
            assert np.array_equal((h + d).astype("f"), v[name])
            for phase, idx in [("all", slice(None)), ("normal", ~y), ("fault", y)]:
                caps.append(
                    dict(
                        **base,
                        model=name,
                        phase=phase,
                        pairs=total,
                        protected=n,
                        share=n / total,
                        b=b,
                        raw_abs=abs(r[idx]).mean(),
                        delta=d[idx].mean(),
                        delta_abs=abs(d[idx]).mean(),
                        sat=(abs(d[idx]) >= 0.95 * b).mean()
                        if flag[-1] == "1"
                        else np.nan,
                        max_abs=abs(d[idx]).max(),
                    )
                )
    scores = {t: rankdata(v[t]) / len(y) for t in SCORES}
    hits = {t: v[t] > cutoffs(k, t)[0] for t in SCORES}
    onset = np.zeros_like(y)
    mid = onset.copy()
    late = onset.copy()
    post = onset.copy()
    spans = events(y)
    major = max(spans, key=lambda x: x[1] - x[0])
    principal = np.zeros_like(y)
    principal[slice(*major)] = True
    for i, j in spans:
        onset[i : min(i + 32, j)] = True
        mid[i + 32 : min(i + 192, j)] = True
        late[i + 192 : j] = True
        end = j
        while end < min(j + 192, len(y)) and not y[end]:
            end += 1
        post[j:end] = True
    top = np.zeros_like(y)
    norm = np.flatnonzero(~y)
    top[
        norm[np.argsort(-v[C][norm], kind="stable")[: int(np.ceil(len(norm) * 0.05))]]
    ] = True
    groups = {
        "all": np.ones_like(y),
        "fault": y,
        "normal": ~y,
        "clean": clean,
        "high_C": top,
        "onset": onset,
        "middle": mid,
        "after192": late,
        "recovery": post,
        "major": principal,
        "others": y & ~principal,
        "major_onset": principal & onset,
        "major_sustain": principal & ~onset,
        "major_after192": principal & late,
    }
    for field in ("coverage", "relation", "available"):
        x = v[field]
        for i, sel in enumerate(
            [
                x < 0.5,
                (x >= 0.5) & (x < 0.9),
                (x >= 0.9) & (x < 0.999999),
                x >= 0.999999,
            ]
        ):
            groups[field + str(i)] = sel
    for label, idx in groups.items():
        if not idx.any():
            continue
        a = dict(**base, phase=label, n=idx.sum(), prevalence=y[idx].mean())
        for key in DETAIL + SCORES:
            a[key] = v[key][idx].mean()
        for key in SCORES:
            a["rank." + key] = scores[key][idx].mean()
            a["alarm." + key] = hits[key][idx].mean()
        for key in ORDER:
            a["sd." + key] = v["a." + key][idx].std()
        a.update(
            down_gate=(v[A][idx] < v[C][idx]).mean(),
            down_head=(v[T][idx] < v[A][idx]).mean(),
            down_total=(v[T][idx] < v[C][idx]).mean(),
        )
        assert (
            abs(sum(a["part." + r] for r in ORDER) + a[C] + a["delta." + T] - a[T])
            < 1e-4
        )
        phases.append(a)
        if label in ("all", "fault", "normal"):
            for key in DETAIL + ORDER + ["R", "X", "W", "eo", "ej", C, A, T]:
                x = v[key][idx]
                hist.append(
                    dict(
                        **base,
                        phase=label,
                        key=key,
                        n=len(x),
                        avg=x.mean(),
                        sd=x.std(),
                        **dict(
                            zip(
                                ("min", "q05", "q25", "median", "q75", "q95", "max"),
                                np.quantile(x, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]),
                            )
                        ),
                    )
                )
    return phases, caps, hist


def run():
    start = time.time()
    stamp = gate()
    with mp.get_context("fork").Pool(12) as pool:
        items = pool.map(
            one, [(k, n) for k in SEEDS for n in axis(k, "public")], chunksize=1
        )
    for j, name in enumerate(["contributions", "bound", "distributions"]):
        save(name, [r for t in items for r in t[j]])
    write(
        OUT / "attribution.json",
        dict(seal=stamp, start=start, seconds=time.time() - start),
    )


if __name__ == "__main__":
    run()
