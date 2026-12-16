"""Joint clustered intervals for marginal ROC-AUC using exact reweighted rank comparisons."""

import sys

import numpy as np

from .common import (
    BLOCK,
    COMP,
    LAYER,
    NREP,
    OLD,
    OUT,
    PLAN,
    SEEDS,
    WIDTHS,
    archive,
    axis,
    bank,
    entries,
    table,
    tasks,
)
from .mechanism import columns
from .real import SCORES, load_scores
from .statistics import counts, exp_groups


def scores(positive, negative, draws):
    """Each row of each draw is one vector of common paired-background weights.
    Inputs are [background, positive or negative cell]. Include ties exactly.
    """
    n = len(positive)
    positive = np.asarray(positive).reshape(n, -1)
    negative = np.asarray(negative).reshape(n, -1)
    flat = negative.ravel()
    order = np.argsort(flat, kind="stable")
    left = np.searchsorted(flat, positive.ravel(), "left", sorter=order)
    right = np.searchsorted(flat, positive.ravel(), "right", sorter=order)
    out = []
    has_ties = np.any(left != right)
    for w in draws:
        total = w.sum(1)
        cdf = np.zeros((len(w), flat.size + 1), dtype=float)
        np.cumsum(w[:, order // negative.shape[1]], axis=1, out=cdf[:, 1:])
        ranks = cdf[:, left]
        if has_ties:
            ranks = 0.5 * (ranks + cdf[:, right])
        sums = ranks.reshape(len(w), n, -1).sum(2)
        out.append(
            np.einsum("ij,ij->i", sums, w)
            / (total**2 * positive.shape[1] * negative.shape[1])
        )
    return np.concatenate(out)


def real(task, panel):
    a, b = axis(task)[2][panel]
    u = np.concatenate([bank(r["file"]) for r in entries(task)])
    origin = axis(task)[0]
    with np.load(PLAN / f"{task}_{panel}.npz") as z:
        plan = dict(z)
    per = [
        load_scores(task, panel, s, u[a - origin : b - origin], plan)[0] for s in SEEDS
    ]
    rows = []
    for width in WIDTHS:
        ok = plan["dist"] <= width
        if not ok.any():
            continue
        key = task, panel, width
        pos = plan["case"][ok] - a
        neg = plan["ctl"][ok] - a
        _, ev, n = np.unique(plan["event"][ok], return_inverse=True, return_counts=True)
        _, block = np.unique(plan["ctl"][ok] // BLOCK, return_inverse=True)
        pairs, inv = np.unique(
            np.column_stack([ev, block]), axis=0, return_inverse=True
        )
        tiny = len(n) < 2 or block.max() == 0

        def draw():
            yield 1.0 / n[ev][None, :]
            if not tiny:
                for w in exp_groups(key, len(pairs), pairs):
                    yield w[:, inv] / n[ev]

        result = []
        for name in SCORES:
            unique = per[:1] if name in COMP else per
            v = np.mean(
                [scores(s[name][pos], s[name][neg], draw()) for s in unique], axis=0
            )
            result.append(np.repeat(v, NREP + 1) if tiny else v)
        all_scores = np.stack(result, 1)
        archive(
            OUT / "ranks" / f"{task}_{panel}_{width}.npz",
            point=all_scores[0],
            draws=all_scores[1:],
            tiny=tiny,
        )
        rows.extend(
            dict(
                task=task, panel=panel, width=width, score=name, auc=col[0], sparse=tiny
            )
            for name, col in zip(SCORES, all_scores.T)
        )
    return rows


def synth(k):
    archive_data = {}
    with np.load(LAYER / f"synthetic{k}.npz") as layer:
        sbs = [np.load(OLD / "mechanism" / f"controlled{s}_{k}.npz") for s in SEEDS]
        for tag in ("weak", "timing0", "timing1", "timing2"):
            weak = tag == "weak"
            ex = "weak" if weak else "timing"
            group = (ex, k if weak else int(tag[-1]))
            data = []
            for f in sbs:
                labels, v = columns(layer, tag, f, SEEDS[len(data)])
                data.append(v[..., 20:])
            out = []
            for j, (_, name) in enumerate(labels[4:]):
                vals = []
                for v in data[:1] if name in COMP else data:
                    n = v.shape[1]
                    pos = (v[1:] if weak else v[2:])[:, :, j].T
                    neg = (v[:1] if weak else v[:2])[:, :, j].T
                    draw = [np.ones((1, n)), *counts(group, n)]
                    vals.append(scores(pos, neg, draw))
                out.append(np.mean(vals, 0))
            archive_data[tag] = np.stack(out, axis=1)
        for f in sbs:
            f.close()
    archive(OUT / "ranks" / f"synthetic{k}.npz", **archive_data)


def run(i, n):
    jobs = [("real", t, p) for t in tasks() for p in ("public", "query")]
    jobs += [("syn", k, None) for k in range(6)]
    results = []
    for kind, t, p in jobs[i::n]:
        if kind == "real":
            results.extend(real(t, p))
        else:
            synth(t)
        print(t, p, flush=True)
    table(f"auc_check_{i}", results, OUT / "shards")


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
