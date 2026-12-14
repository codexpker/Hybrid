"""Paired resampling for the two preset synthetic tasks, conditional on fixed weights."""

import numpy as np
from .correspondence_evaluate import save, ROOT
from .guided_metrics import levels, compare


def bootstrap(x, normals, w):
    # Each column of x belongs to one background. Sorting handles exact ties.
    clean = x[:normals].ravel()
    test = x[normals:].ravel()
    idx = clean.argsort()
    a = np.searchsorted(clean[idx], test, "left")
    b = np.searchsorted(clean[idx], test, "right")
    out = []
    for chunk in np.array_split(w, 10):
        mass = np.tile(chunk, (1, normals))[:, idx] / normals
        cdf = np.pad(mass.cumsum(1), ((0, 0), (1, 0)))
        rank = (cdf[:, a] + cdf[:, b]) * 0.5
        out.append((rank.reshape(len(chunk), -1, x.shape[1]).mean(1) * chunk).sum(1))
    est = np.concatenate(out)
    np.testing.assert_allclose(est[0], compare(clean, test, np.inf)["auc"], atol=1e-10)
    return est


def paired():
    rng = np.random.default_rng(409831)
    samples = {}
    results = {}
    for k in range(6):
        data = [
            np.load(ROOT / "mechanism" / (tag + "2025") / f"{k}.npz")
            for tag in ["SynBase", "SynRelation"]
        ]
        for bank in ["confirm", "timing0", "timing1", "timing2"]:
            weak = bank == "confirm"
            ident = k if weak else bank
            size = data[0][bank].shape[1]
            if ident not in samples:
                samples[ident] = (
                    np.vstack(
                        [np.ones(size), rng.multinomial(size, [1 / size] * size, 1000)]
                    )
                    / size
                )
            rec = [
                d["confirm_order"][:, 4] if weak else d["receiver" + bank[-1]]
                for d in data
            ]
            assert np.array_equal(*rec)
            for read, i in [("official", 0), ("A2", 5)]:
                for level in ["local", "system"]:
                    a, b = [
                        bootstrap(
                            levels(d[bank], rec[0], i)[level],
                            1 if weak else 2,
                            samples[ident],
                        )
                        for d in data
                    ]
                    key = ("weak" if weak else "timing", read, level)
                    results.setdefault(key, []).append(b - a)
        for d in data:
            d.close()
    rows = []
    for (task, read, level), values in results.items():
        delta = np.mean(values, axis=0)
        lo, hi = np.quantile(delta[1:], [0.025, 0.975])
        rows.append(
            dict(
                task=task, read=read, level=level, auc_change=delta[0], low=lo, high=hi
            )
        )
    save("intervals", rows)


if __name__ == "__main__":
    paired()
