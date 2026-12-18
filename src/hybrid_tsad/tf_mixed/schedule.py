"""No target labels, support metadata or Target instances."""

import sys
import time
import hashlib
from pathlib import Path
import numpy as np
from ..lag_masked.data import Source, INPUT, write
from ..lag_masked.time_adapt import Pool
from ..conditional_local_events.events import interval
from ..tf_pool.common import ROOT as V6, folder as old
from .common import N, CFG, ROOT, YEARS, read, digest, DOM


def arrays(d):
    if d in DOM:
        p = Pool(d)
        assert p.identity["plan"] == CFG["targets"][d]
        return [
            x[: p.details[t]["hi"] - p.details[t]["origin"] + 1]
            for x, t in zip(p.records, p.names)
        ]
    return sum((list(g) for g in Source().groups["fit"]), [])


def window(arr, id, e):
    x = arr[id][e - 191 : e + 1].T.copy().astype("float32")
    assert x.shape[-1] == 192
    return x


def make(path):
    start = time.time()
    ROOT.mkdir(exist_ok=False, parents=True)
    assert digest(V6 / "release/identity.json") == CFG["identity"]
    ident = read(V6 / "release/identity.json")
    for f, h in ident["source"].items():
        assert (
            hashlib.sha256(
                (Path(__file__).parents[1] / "tf_pool" / f)
                .read_bytes()
                .replace(b"\r\n", b"\n")
            ).hexdigest()
            == h
        )
    for y in YEARS:
        for k in ["heads", "frozen", "verified", "seal", "controlled"]:
            assert digest(old(y) / (k + ".json")) == ident["seeds"][str(y)][k]
    rng = np.random.default_rng(CFG["edit"])
    g = rng.permutation(np.arange(N) % 8)
    phase = g // 2
    time_bounds = np.array([interval(rng, CFG["types"][k]) for k in phase])
    a = dict(group=g, bounds=time_bounds, loc=rng.random(N), size=rng.uniform(1, 6, N))
    good = np.ones(N, bool)
    devices = {}
    stats = {}
    for d in [*DOM, "extra"]:
        records = arrays(d)
        if d in DOM:
            pool = Pool(d)
            for y in YEARS:
                q = next(j for j in read(path) if j["domain"] == d and j["seed"] == y)
                assert (
                    pool.details == q["devices"]
                    and pool.names == q["order"]
                    and q["plan"] == pool.identity["plan"]
                )
            ids = pool.ids.ravel()
            ends = pool.ends.ravel().copy()
            domain = ids
            count = 0
            for j, t in enumerate(pool.names):
                v = pool.details[t]
                origin = v["origin"]
                cut = v["query"][0] - 191
                assert v["lo"] - 191 >= origin and v["hi"] < cut
                count += np.diff(v["query"])[0]
                info = read(INPUT / t / "identity.json")
                assert (
                    v["numeric"] == info["numeric"]
                    and v["query"] == info["panels"]["query"]
                )
                devices[t] = dict(
                    **v,
                    public=info["panels"]["public"],
                    gap=cut - v["hi"] - 1,
                    channels=info["channels"],
                    unique=int(np.unique(ends[ids == j]).size),
                )
                ends[ids == j] -= origin
            assert count == CFG["query"][d]
        else:
            rng = np.random.default_rng(CFG["source"])
            domain = rng.permutation(np.arange(N) % 2)
            lim = len(Source().groups["fit"][0])
            ids = np.where(
                domain == 0,
                rng.integers(lim, size=N),
                rng.integers(lim, len(records), size=N),
            )
            ends = rng.integers(191, [len(records[i]) for i in ids])
        channels = np.full(N, -1)
        amps = np.zeros(N)
        for i, (j, e) in enumerate(zip(ids, ends)):
            x = window(records, j, e)
            ok = np.isfinite(x[:, -1])
            if not phase[i]:
                ok &= np.isfinite(np.diff(x[:, :160])).any(1)
            candidates = np.flatnonzero(ok)
            if not len(candidates):
                good[i] = False
                continue
            c = candidates[int(len(candidates) * a["loc"][i])]
            channels[i] = c
            size = a["size"][i]
            if not phase[i]:
                delta = np.diff(x[c, :160])
                size = 0.35 * max(
                    0.01, float(delta[np.isfinite(delta)].std() / np.sqrt(2))
                )
            amps[i] = (1 if g[i] % 2 else -1) * size
        for name, value in dict(
            record=ids, end=ends, channel=channels, amp=amps, domain=domain
        ).items():
            a[d + name] = value
        print("ready", d, int(good.sum()))
    a["valid"] = good
    rng = np.random.default_rng(CFG["peer"])
    for d in [*DOM, "extra"]:
        ids, ends, domain = [a[d + k] for k in ("record", "end", "domain")]
        peer = np.full(N, -1)
        for j in np.unique(ids):
            idx = np.flatnonzero((ids == j) & good)
            order = idx[np.argsort(ends[idx], kind="stable")]
            v = ends[order]
            lo = np.searchsorted(v, v - 191)
            hi = np.searchsorted(v, v + 191, side="right")
            n = lo + len(v) - hi
            take = rng.integers(np.maximum(n, 1))
            sel = np.where(take < lo, take, hi + take - lo)
            peer[order[n > 0]] = order[sel[n > 0]]
        ix = peer >= 0
        assert (
            np.all(good[peer[ix]])
            and np.all(ids[peer[ix]] == ids[ix])
            and np.all(abs(ends[peer[ix]] - ends[ix]) >= 192)
        )
        a[d + "peer"] = peer
        stats[d] = dict(fallback=int((good & ~ix).sum()), counts=[])
        for j in np.unique(domain):
            counts = np.bincount(g[good & (domain == j)], minlength=8)
            assert counts.min() > 0
            stats[d]["counts"].append(counts.tolist())
    np.savez(ROOT / "plans.npz", **a)
    write(
        ROOT / "lock.json",
        dict(
            started=start,
            config=CFG,
            plans=digest(ROOT / "plans.npz"),
            devices=devices,
            valid=int(good.sum()),
            stats=stats,
            seconds=time.time() - start,
        ),
    )
    print("locked", stats["extra"])


if __name__ == "__main__":
    make(Path(sys.argv[1]))
