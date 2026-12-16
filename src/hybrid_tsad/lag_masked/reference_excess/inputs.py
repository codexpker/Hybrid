"""Freeze all input identities, including the new blind synthetic backgrounds, before scoring."""

import numpy as np
import pandas as pd

from ..conditional_validity import common as cv
from .common import (
    CONFIRM,
    LEGACY,
    OLD,
    OUT,
    WEAK,
    hash_array,
    plans,
    subjects,
    table,
    write,
)


def build():
    from .. import guided_synthetic as g
    from ..generic_structure import location
    from ..fusion_normal import SK
    from ..interval_relation import ROLES

    checks = []
    for task in cv.tasks():
        for panel in ("public", "query"):
            p = plans(task, panel)
            checks.append(
                dict(
                    task=task,
                    panel=panel,
                    sha=cv.digest(cv.PLAN / f"{task}_{panel}.npz"),
                    width50=int((p["dist"] <= 0.5).sum()),
                    width25=int((p["dist"] <= 0.25).sum()),
                )
            )
    assert sum(x["width50"] for x in checks) == 46266
    table("plans", checks)
    orig = pd.read_csv(LEGACY / "rebuild.csv").drop_duplicates(["seed", "layer"])
    assert len(orig) == 18
    registry = []
    for r in orig.itertuples():
        path = OLD / "mechanism" / f"controlled{r.seed}_{r.layer}.npz"
        assert cv.digest(path) == r.sha
        registry.append(dict(bank=path.name, role="controlled", sha256=r.sha))
    for k, meta in cv.index().items():
        if k.endswith("_adapt"):
            continue
        path = OLD / (k + (".npz" if k.startswith("score_") else ".npy"))
        assert cv.digest(path) == meta["sha"]
        registry.append(
            dict(
                bank=path.name,
                role=k.split("_")[0].rstrip("0123456789"),
                sha256=meta["sha"],
            )
        )
    for seed in cv.SEEDS:
        model = location("real", "Time", seed, "G")
        assert cv.digest(model) == cv.cfg(seed)["model"]
        registry.append(
            dict(bank=f"Time-G-{seed}", role="checkpoint", sha256=cv.digest(model))
        )
    table("parent_assets", registry)
    seg = pd.read_csv(SK / "segments.csv")
    assert set("sk_" + str(i) for i in seg[seg.scored > 0].segment) == {
        s for s in subjects() if s.startswith("sk_")
    }
    table("segments", seg)
    names = ("timing0", "timing1", "timing2", "timing3", "weak", "weak_new", "cal")
    old_banks = g.timing.BANKS
    clean = g.timing.CLEAN
    assert len(old_banks) == len(clean) == 2
    g.timing.BANKS = (
        *old_banks,
        ("confirm", 2026135000, 2026136000),
        ("excess", CONFIRM, CONFIRM + 1000),
    )
    g.timing.CLEAN = (*clean, 2026137000, CONFIRM + 2000)
    assert g.timing.RECORDS == 96
    meta = []
    seen = {k: {} for k in ["seed", "driver", "input"]}

    def mark(kind, keys, tag):
        for key in keys:
            # The same timing ID deliberately links all six lag/noise conditions.
            if seen[kind].setdefault(key, tag) != tag:
                raise AssertionError((kind, tag, key))

    try:
        for k, (lag, noise) in enumerate(g.STRATA):
            for name in names:
                if name.startswith("timing"):
                    batch = int(name[-1])
                    base = g.timing.BANKS[batch][1]
                    z, perm, *_ = g.timing.inputs(batch, lag, noise)
                    arrays = z[:4]
                    order = perm.argsort(1)
                    tag = name
                    # Also reserve the held-out clean streams, outside the scored four cells.
                    mark(
                        "seed",
                        range(g.timing.CLEAN[batch], g.timing.CLEAN[batch] + 96),
                        tag + "_clean",
                    )
                    mark("input", [hash_array(m) for m in z[4]], tag + "_clean")
                elif name == "cal":
                    base = ROLES["cal"][0] + 100000 * k
                    x, order = g.sample("cal", k)
                    arrays = x[None]
                    tag = f"cal-{k}"
                else:
                    base = (65000000 if name == "weak" else WEAK) + 100000 * k
                    x, order = g.batch(base, 1024, k)
                    arrays = np.stack(
                        [x]
                        + [
                            g.edit(x, order[:, [0, 4]], s * 0.35 * noise, 8)
                            for s in (1, -1)
                        ]
                    )
                    tag = f"{name}-{k}"
                arrays = arrays.astype("float32", copy=False)
                n = len(order)
                assert arrays.shape == (len(arrays), n, 192, 8)
                mark("seed", range(base, base + n), tag)
                hashes = [
                    hash_array(np.random.default_rng(i).normal(size=(384, 4)))
                    for i in range(base, base + n)
                ]
                assert len(set(hashes)) == n
                mark("driver", hashes, tag)
                mark("input", [hash_array(z) for cell in arrays for z in cell], tag)
                # System inputs never contain the order array. It is retained for analysis only.
                h = cv.archive(
                    OUT / "inputs" / f"{name}_{k}.npz", x=arrays, order=order
                )
                meta.append(
                    dict(
                        batch=name,
                        stratum=k,
                        lag=lag,
                        noise=noise,
                        start=base,
                        n=n,
                        cells=len(arrays),
                        input_sha=hash_array(arrays),
                        order_sha=hash_array(order),
                        drivers=hash_array(np.array(hashes, dtype="S64")),
                        bank=h,
                    )
                )
    finally:
        g.timing.BANKS = old_banks
        g.timing.CLEAN = clean
    t = table("backgrounds", meta)
    assert len(t) == 42 and t.input_sha.nunique() == 42
    write(
        OUT / "registered.json",
        dict(
            parent="ead39f0f419e2466fbcd9a3d45e3f4c992fe4d9b",
            inputs=len(meta),
            unique_drivers=len(seen["driver"]),
            score_slots=len(seen["input"]),
            plan_count=len(checks),
            index=cv.INDEX,
            manifest=cv.digest(OUT / "tables" / "backgrounds.csv"),
        ),
    )
    print(
        "Verified frozen receipts and disjoint inputs",
        len(registry),
        len(meta),
        len(seen["driver"]),
        flush=True,
    )


if __name__ == "__main__":
    build()
