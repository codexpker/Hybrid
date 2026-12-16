"""Build once on ADAPT only. Training consumes the sealed plan without labels."""

from pathlib import Path
import json
import heapq
import hashlib
import numpy as np
import pandas as pd
from ..time_adapt import Pool, digest
from ..dn_read_adapt.training import plan

ROOT = Path("results/lag_masked_dn_read_normal_reference_v1")
PERMISSION = "diagnostic_normal_reference"


def replace(original, y, rng):
    assert y.ndim == 1 and original.min() >= 191 and original.max() < len(y)
    assert np.isin(y, [0, 1]).all()
    sums = np.r_[0, np.cumsum(y, dtype=np.int64)]

    def normal(e):
        return sums[e + 1] == sums[e - 191]

    keep = normal(original)
    candidates, counts = np.unique(original[keep], return_counts=True)
    if not len(candidates):
        return None, keep
    q = [
        (int(counts[i]), j, int(candidates[i]))
        for j, i in enumerate(rng.permutation(len(candidates)))
    ]
    heapq.heapify(q)
    ref = original.copy()
    for k in np.flatnonzero(~keep):
        n, j, e = q[0]
        ref[k] = e
        heapq.heapreplace(q, (n + 1, j, e))
    assert np.array_equal(ref == original, keep) and normal(ref).all()
    np.testing.assert_array_equal(np.unique(ref), candidates)
    return ref, keep


def stats(x, ends, origin):
    vals = []
    for i in range(0, len(ends), 128):
        a = x[ends[i : i + 128, None] - origin + np.arange(-191, 1)].astype("float64")
        assert np.isfinite(a).all()
        vals.append(
            np.stack([(a * a).mean((1, 2)), (np.diff(a, axis=1) ** 2).mean((1, 2))], 1)
        )
    pos, c = np.unique(ends, return_counts=True)
    return np.column_stack((ends, np.vstack(vals))), dict(
        unique=len(pos),
        repeats=len(ends) - len(pos),
        max_exposure=c.max(),
        effective_endpoints=len(ends) ** 2 / float(c @ c),
        covered_points=192 + np.minimum(np.diff(pos), 192).sum(),
    )


def describe(a):
    return {
        name + "_" + key: value
        for name, v in zip(("end", "energy", "diff_energy"), a.T, strict=True)
        for key, value in zip(
            ("mean", "min", "p05", "p25", "p50", "p75", "p95", "max"),
            [v.mean(), *np.quantile(v, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])],
            strict=True,
        )
    }


def fingerprint(ids, ends):
    return hashlib.sha256(ids.tobytes() + ends.tobytes()).hexdigest()


def build(domain):
    from ..fusion_evaluate import labels

    pool = Pool(domain)
    assert pool.identity["plan"] == plan["targets"][domain] and pool.names == sorted(
        pool.names
    )
    path = ROOT / "plans" / domain
    path.mkdir(exist_ok=False, parents=True)
    out = pool.ends.copy()
    rng = np.random.default_rng(260121)
    coverage = []
    desc = []
    joined = {"U": [], "NREF": []}
    for j, t in enumerate(pool.names):
        ix = pool.ids == j
        orig = pool.ends[ix]
        origin = pool.details[t]["origin"]
        stop = int(orig.max()) + 1
        assert origin == 0 and stop <= pool.details[t]["query"][0] - 191
        if t == "PSM":
            raw = pd.read_csv("data/psm_original/test.csv", nrows=stop)
            assert (
                len(raw) == stop
                and np.all(np.diff(raw.iloc[:, 0]) == 1)
                and not raw.isna().any().any()
            )
        else:
            assert ix.sum() in (1142, 1143) and ix.sum(1).max() == 1
        # labels_for checks the contiguous original machine row index.
        y = np.asarray(labels(t))[:stop]
        ref, keep = replace(orig, y, rng)
        coverage.append(
            dict(
                domain=domain,
                task=t,
                slots=len(orig),
                replaced=(~keep).sum(),
                contaminated=1 - keep.mean(),
                unchanged=keep.sum(),
                candidates=len(np.unique(orig[keep])),
                clean=ref is not None,
            )
        )
        if ref is None:
            continue
        out[ix] = ref
        for arm, e in (("U", orig), ("NREF", ref)):
            a, counts = stats(pool.records[j], e, origin)
            desc.append(dict(domain=domain, task=t, arm=arm, **counts, **describe(a)))
            joined[arm].append(a)
    cov = pd.DataFrame(coverage)
    cov.to_csv(path / "coverage.csv", index=False)
    print(cov.to_string(index=False), flush=True)
    if not cov.clean.all():
        return
    for arm, parts in joined.items():
        desc.append(
            dict(domain=domain, task="all_slots", arm=arm, **describe(np.vstack(parts)))
        )
    pd.DataFrame(desc).to_csv(path / "distribution.csv", index=False)
    assert out.shape == (2000, 16) and (out != pool.ends).sum() == cov.replaced.sum()
    np.savez(path / "schedule.npz", ids=pool.ids, original=pool.ends, ends=out)
    row = dict(
        domain=domain,
        permission=PERMISSION,
        original=pool.identity["plan"],
        stream=260121,
        slots=out.size,
        replaced=int(cov.replaced.sum()),
        unique=int(cov.candidates.sum()),
        file=digest(path / "schedule.npz"),
        target_plan=fingerprint(pool.ids, out),
        device_slots=hashlib.sha256(pool.ids.tobytes()).hexdigest(),
    )
    (path / "manifest.json").write_text(json.dumps(row, indent=2))
    print(row, flush=True)


def sealed(domain):
    p = ROOT / "plans" / domain
    meta = json.loads((p / "manifest.json").read_text())
    pool = Pool(domain)
    assert (
        meta["permission"] == PERMISSION
        and pool.identity["plan"] == meta["original"] == plan["targets"][domain]
    )
    assert digest(p / "schedule.npz") == meta["file"]
    with np.load(p / "schedule.npz") as data:
        np.testing.assert_array_equal(pool.ids, data["ids"])
        np.testing.assert_array_equal(pool.ends, data["original"])
        pool.ends = data["ends"]
    assert fingerprint(pool.ids, pool.ends) == meta["target_plan"]
    return pool, meta


if __name__ == "__main__":
    for domain in ("PSM", "SMD"):
        build(domain)
