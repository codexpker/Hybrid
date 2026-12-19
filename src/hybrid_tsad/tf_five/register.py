"""Seal all schedules and disjoint evaluation backgrounds before fitting."""

import numpy as np
from ..tf_mixed import common as v7
from ..tf_pool import common as v6
from ..lag_masked.time_adapt import Pool
from ..lag_masked import guided_synthetic as g
from ..lag_masked.data import Source
from .numeric import records as panels
from .stream import stream, normal_plan, generator
from .plan import ROOT, SRC, WIDTH, SEEDS, tests, manifest, read, digest, write, sha


def special():
    weak = dict(
        historical=(65000000, 1024),
        pilot=(94000000, 2048),
        confirm=(1382000000, 2048),
        dev=(int(generator(91219012, 0, 0).integers(100000000, 500000000)), 512),
        new=(int(generator(91219021, 0, 0).integers(500000000, 900000000)), 2048),
    )
    timing = dict(
        old=[(a[1], 96) for a in g.timing.BANKS[:2]] + [(2026135000, 96)],
        dev=[(91219013 + 1000000, 128)],
        new=[(91219022 + 2000000 + i * 100000, 96) for i in range(3)],
    )
    return weak, timing


def dev_general():
    src = Source()
    out = []
    counts = []
    for d, records in enumerate(src.groups["select"]):
        panel = src.panel("select", d)
        rng = generator(91219011, d, 0)
        groups = []
        for j, x in enumerate(records):
            mask = np.zeros(len(x), bool)
            for a, b in panel:
                if a == j:
                    mask[b - 191 : b + 1] = True
            ok = []
            end = -1
            for i in np.flatnonzero(~mask):
                if i >= end and i + 192 <= len(x) and not mask[i : i + 192].any():
                    ok.append([j, int(i + 191)])
                    end = i + 192
            groups.append(rng.permutation(ok).tolist())
        counts.append(list(map(len, groups)))
        out.append(
            [
                row[i]
                for i in range(max(counts[-1], default=0))
                for row in groups
                if i < len(row)
            ][:256]
        )
    return dict(counts=counts, indices=out, fallback=min(map(len, out)) < 32)


def run(recheck=False):
    tests()
    cfg = manifest()
    assert read(SRC / "plan.json") == cfg
    reg = ROOT / "lock.json"
    assert recheck or not reg.exists()
    if recheck:
        reg = ROOT / "numeric_lock.json"
    ROOT.mkdir(exist_ok=True, parents=True)
    lock = v7.locked()
    assert digest(v6.ROOT / "release/identity.json") == v7.CFG["identity"]
    ident = read(v6.ROOT / "release/identity.json")
    assets = {}
    for k in SEEDS:
        f = v6.folder(k)
        for a in ["heads", "frozen", "seal", "verified", "controlled"]:
            assert digest(f / (a + ".json")) == ident["seeds"][str(k)][a]
        assets[k] = dict(
            schedule=normal_plan(k)[2],
            frozen=digest(f / "frozen.json"),
            heads=digest(f / "heads.json"),
        )
    print("assets", assets)
    plan = np.load(v7.ROOT / "plans.npz")
    assert np.bincount(plan["extradomain"]).tolist() == [16000] * 2
    for d, n in WIDTH.items():
        pool = Pool(d)
        assert pool.identity["plan"] == v7.CFG["targets"][d]
        assert np.array_equal(pool.ids.ravel(), plan[d + "record"])
        total = 0
        for j, t in enumerate(pool.names):
            a = lock["devices"][t]
            e = pool.ends.ravel()[pool.ids.ravel() == j]
            assert np.array_equal(
                e - a["origin"], plan[d + "end"][plan[d + "record"] == j]
            )
            start, stop = a["query"]
            total += stop - start
            assert e.min() - 191 >= a["origin"] and e.max() < start - 191
        assert total == n
    public = {t: ends for t, ends, *_ in panels()}
    assert len(public) == 67 and sum(b - a for a, b in public.values()) == 1253722
    dev = dev_general()
    print("isolation", len(public), dev["counts"], dev["fallback"])
    streams = {}
    seen = set()
    for seed, n in [(91219001, 2000), (91219002, 1200), (91219031, 2000)]:
        a, ids = stream(seed, n)
        streams[seed] = a
        seen.update(ids)
        print(a)
    weak, timing = special()
    indices = set()
    banks = {}
    for name, (first, n) in weak.items():
        for i in range(6):
            start = first + i * 100000
            x, _ = g.batch(start, n, i)
            s = set(range(start, start + n))
            assert not s & indices
            indices.update(s)
            hs = {sha(t.T.astype("float32").tobytes()) for t in x}
            assert len(hs) == n and not hs & seen
            seen.update(hs)
            banks[f"{name}{i}"] = sha(x.tobytes())
    for name, sets in timing.items():
        for start, n in sets:
            s = set(range(start, start + n))
            assert not s & indices
            indices.update(s)
            # Exact driver draws are shared across timing strata as in the archived banks.
            banks[f"{name}_{start}"] = sha(
                b"".join(
                    np.random.default_rng(i).normal(size=(384, 4)).tobytes()
                    for i in sorted(s)
                )
            )
    write(
        reg,
        dict(
            plan=cfg,
            assets=assets,
            dev=dev,
            public=public,
            devices=lock["devices"],
            slots=lock["plans"],
            streams=streams,
            weak=weak,
            timing=timing,
            banks=banks,
        ),
    )
    print("locked", digest(reg))


if __name__ == "__main__":
    run()
