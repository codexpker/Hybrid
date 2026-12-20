"""Post-seal diagnostic pairs, never used to supervise any model."""

import time, multiprocessing as mp
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from .plan import ROOT, OUT, SEEDS, C, F, L, CD, T, Q, read, write, cfg
from .real import gate, axis, domain, save, data, events, cutoffs

KEYS = [F, L, "q." + T, T, CD, "q." + CD, C, "gap", "impact", "live", *Q[:2]]


def centers(k):
    return np.asarray(read(ROOT / f"cache/{k}/done.json")["centers"])


def compare(k, pos, neg, **tag):
    # Subtract common per-path constants in double precision so order and ties are unchanged.
    m = centers(k)[:2]
    a = pos[:, :2].astype(float) - m
    b = neg[:, :2].astype(float) - m
    f, l = (a > b).T
    tie = (a == b).any(1)
    groups = {
        "both": f & l,
        "F_only": f & ~l & ~tie,
        "L_only": l & ~f & ~tie,
        "wrong": ~f & ~l & ~tie,
        "tie": tie,
    }
    impossible = a.max(1) < b.min(1)
    assert (sum(groups.values()) == 1).all() and not (
        impossible & ~groups["wrong"]
    ).any()
    hit = pos[:, 3] > neg[:, 3]
    direct = pos[:, 4] > neg[:, 4]
    q = 0.5 * (pos[:, 2] + neg[:, 2])
    qd = 0.5 * (pos[:, 5] + neg[:, 5])
    z = dict(
        seed=k,
        **tag,
        n=len(pos),
        blocked=int(impossible.sum()),
        edge_tie=int((a.max(1) == b.min(1)).sum()),
        hit=int(hit.sum()),
        hit_ties=int((pos[:, 3] == neg[:, 3]).sum()),
        direct=int(direct.sum()),
    )
    for key, mask in groups.items():
        z[key] = int(mask.sum())
        z["hit_" + key] = int((hit & mask).sum())
        z["direct_" + key] = int((direct & mask).sum())
        z["qsum_" + key] = float(q[mask].sum())
        z["qdirect_" + key] = float(qd[mask].sum())
    z["blocked_hit"] = int((impossible & hit).sum())
    return z


def describe(x, **tag):
    r = dict(**tag, n=len(x))
    for name, a in zip(KEYS, x.T):
        r[name] = float(a.mean())
        if name in ("gap", "impact", "q." + T, "q." + CD):
            r[name + ".sd"] = float(a.std())
            for field, v in zip(
                ("p05", "median", "p95"), np.quantile(a, [0.05, 0.5, 0.95])
            ):
                r[name + "." + field] = float(v)
    return r


def real(arg):
    k, ordinal, name = arg
    file, start, y, clean, x = data(k, "public", name, KEYS)
    base = dict(domain=domain(name), task=name, file=file)
    if not y.any() or y.all():
        return [], [], []
    m = centers(k)
    assert x[:, 9].min() == 1 and x[:, 2].min() >= 0 and x[:, 2].max() <= 1
    ends = x[:, :2] - m[:2] + m[2]
    # Check exact endpoint identities and alarms after matching translations.
    for j, arm in enumerate([F, L]):
        cut = cutoffs(k, arm)[0]
        assert np.array_equal(x[:, j] > cut, ends[:, j] > (cut - m[j] + m[2]))
        assert np.array_equal(rankdata(x[:, j]), rankdata(ends[:, j]))
    np.testing.assert_allclose(x[:, 8] + ends[:, 1], x[:, 3], atol=3e-6, rtol=1e-6)
    assert (x[:, 3] >= ends.min(1) - 1e-4).all() and (
        x[:, 3] <= ends.max(1) + 1e-4
    ).all()
    order = cfg()["pair_sampling"]
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    size = len(pos) * len(neg)
    cap = order["cap"]
    if size > cap:
        g = np.random.default_rng(np.random.SeedSequence([order["seed"], ordinal]))
        a = g.choice(pos, size=cap)
        b = g.choice(neg, size=cap)
    else:
        a = np.repeat(pos, len(neg))
        b = np.tile(neg, len(pos))
    pairs = [compare(k, x[a], x[b], **base, ordinal=ordinal, population=int(size))]
    groups = {"normal": ~y, "clean": clean, "fault": y}
    high = np.zeros_like(y)
    high[
        neg[np.argsort(-x[neg, 6], kind="stable")[: int(np.ceil(len(neg) * 0.05))]]
    ] = True
    groups["high_C"] = high
    reports = []
    for i, j in events(y):
        end = j
        while end < min(j + 192, len(y)) and not y[end]:
            end += 1
        length = j - i
        for key, sl in [
            (
                "short" if length <= 32 else "medium" if length < 192 else "long",
                slice(i, j),
            ),
            ("onset", slice(i, min(i + 32, j))),
            ("middle", slice(i + 32, min(i + 192, j))),
            ("after192", slice(i + 192, j)),
            ("recovery", slice(j, end)),
        ]:
            groups.setdefault(key, np.zeros_like(y))[sl] = True
            if sl.stop > sl.start:
                reports.append(
                    describe(
                        x[sl], seed=k, **base, start=start + i, length=length, phase=key
                    )
                )
    summary = [
        describe(x[idx], seed=k, **base, phase=key)
        for key, idx in groups.items()
        if idx.any()
    ]
    return pairs, summary, reports


def controls(k):
    d = ROOT / f"scores/{k}/controlled"
    doc = read(d / "done.json")
    ids = [doc["names"].index(i) for i in KEYS]
    z = np.load(d / "bank.npz")
    pairs = []
    groups = []

    def add(task, name, a, b, s=-1, j=-1):
        pairs.append(compare(k, a, b, task=task, direction=name, stratum=s, bank=j))

    for s in range(6):
        for tag in ("historical", "confirm", "new", "fresh", "v12"):
            x = z[f"{tag}_{s}"][..., ids].astype(float)
            for i in range(1, len(x)):
                size = [8, 6, 12][(i - 1) // 2]
                add(tag + str(size), "positive" if i % 2 else "negative", x[i], x[0], s)
        for tag in ("old", "new", "fresh", "v12"):
            for j in range(3):
                x = z[f"t_{tag}_{s}_{j}"][..., ids].astype(float)
                for key, a, b in [
                    ("hEL", 2, 1),
                    ("hLE", 3, 0),
                    ("gEL", 2, 0),
                    ("gLE", 3, 1),
                ]:
                    add("timing_" + tag, key, x[a], x[b], s, j)
    index = defaultdict(list)
    for i, (no, sign, task, cell) in enumerate(z["labels"]):
        assert int(no) == len(index[task, sign, cell])
        index[task, sign, cell].append(i)
    x = z["ctrl"][:, ids].astype(float)
    for (task, sign, cell), i in index.items():
        groups.append(describe(x[i], seed=k, task=task, sign=sign, cell=cell))
        ref = (
            ["J", "N"]
            if cell in ("D", "R") and task == "ramp"
            else ["J"]
            if cell == "R"
            else ["normal"]
            if cell == "legal_step"
            else ["N"]
            if cell == "J" and task == "ramp"
            else []
        )
        for name in ref:
            add(task, cell + "-" + name + "_" + sign, x[i], x[index[task, sign, name]])
    return pairs, groups


def run():
    start = time.time()
    stamp = gate()
    with mp.get_context("fork").Pool(10) as pool:
        results = pool.map(
            real,
            [(k, i, name) for k in SEEDS for i, name in enumerate(axis(k, "public"))],
            chunksize=1,
        )
    for i, key in enumerate(["real_pairs", "allocation", "allocation_events"]):
        save(key, [r for v in results for r in v[i]])
    banks = [controls(k) for k in SEEDS]
    for i, key in enumerate(["control_pairs", "allocation_controls"]):
        save(key, [r for v in banks for r in v[i]])
    write(
        OUT / "attribution.json",
        dict(seal=stamp, start=start, seconds=time.time() - start),
    )


if __name__ == "__main__":
    run()
