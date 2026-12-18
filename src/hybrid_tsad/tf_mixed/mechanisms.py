"""Recompute V6 strata using frozen response banks. Shared paired draws."""

import time
from collections import defaultdict
import multiprocessing as mp
import numpy as np
import pandas as pd
from ..tf_pool import mechanisms as prev
from ..tf_pool.common import ROOT as V6, write
from ..conditional_response.campaign import wait
from .common import (
    ROOT,
    YEARS,
    folder,
    read,
    digest,
    ARMS,
    save,
    byseed,
    interval,
)

MODELS = ARMS + ["PSM-U-off", "SMD-U-off"]


def one(job):
    y, m = job
    d = DATA[y]
    key = m.removesuffix("-off")
    cut = FITS[y][key]["off" if key != m else "cut"]
    outputs = defaultdict(list)
    details = []

    def add(task, direction, p, w, k=-1, bank=-1):
        v = prev.bootstrap(p, w, cut)
        lag, sig = prev.g.STRATA[k] if k >= 0 else (0, 0)
        details.append(
            dict(
                seed=y,
                arm=m,
                task=task,
                direction=direction,
                lag=lag,
                sigma=sig,
                bank=bank,
                **dict(zip(prev.FIELDS, v[0])),
            )
        )
        for label in ["both", "low" if sig < 0.1 else "high"] if k >= 0 else ["both"]:
            outputs[task, direction, label].append(v)

    for k in range(6):
        for name in prev.WEAK:
            z = d[f"{m}_{name}_{k}"]
            for sign, p in prev.named(z, "weak").items():
                add(name, sign, p, W[z.shape[1]][k], k)
        for j in range(3):
            for sign, p in prev.named(d[f"{m}_t{k}_{j}"], "timing").items():
                add("timing", sign, p, M[j], k, j)
    a = d[m + "_ctrl"]
    add(
        "step",
        "both",
        tuple(
            a[(d["labels"][:, 2] == "step") & (d["labels"][:, 3] == c)][None, :]
            for c in ("normal", "legal_step")
        ),
        U,
    )
    return {k: np.mean(v, 0) for k, v in outputs.items()}, details


def run():
    global DATA, FITS, W, M, U
    for y in YEARS:
        wait(folder(y) / "sealed.json")
    start = time.monotonic()
    prev.ROOT = ROOT
    prev.KERNEL = prev.compile_kernel()
    rng = np.random.default_rng(121804)

    def weights(n):
        return np.vstack(
            [np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=1000)]
        ).astype(np.int32)

    U = weights(256)
    W = {n: [weights(n) for _ in range(6)] for n in (1024, 2048)}
    rng = np.random.default_rng(121800)
    M = [weights(96) for _ in range(3)]
    DATA = {}
    FITS = {}
    for y in YEARS:
        p = folder(y)
        assert digest(p / "control.npz") == read(p / "sealed.json")["ctrl"]
        DATA[y] = dict(np.load(p / "control.npz"))
        FITS[y] = read(p / "weights.json")["fits"]
    jobs = [(y, m) for y in YEARS for m in MODELS]
    with mp.get_context("fork").Pool(8) as pool:
        results = dict(zip(jobs, pool.map(one, jobs)))
    save("strata", [r for _, rows in results.values() for r in rows])
    records = []
    diffs = []
    for task, sign, noise in results[jobs[0]][0]:
        bank = {
            m: byseed([results[y, m][0][task, sign, noise] for y in YEARS])
            for m in MODELS
        }
        for m in MODELS:
            for seed, v in bank[m].items():
                fields = dict(seed=seed, arm=m, task=task, direction=sign, noise=noise)

                def entry(a):
                    row = dict(fields)
                    for i, k in enumerate(prev.FIELDS):
                        row[k] = a[0, i]
                        for s, h in interval(a[1:, i]).items():
                            row[k + "_" + s] = h
                    return row

                records.append(entry(v))
                refs = [] if m == "Z" else ["Z"]
                if m.endswith("-U"):
                    refs += ["S", "S-extra", m + "-off"]
                for r in refs:
                    diffs.append(dict(reference=r, **entry(v - bank[r][seed])))
    save("mechanisms", records)
    save("mechanism_delta", diffs)
    df = pd.DataFrame(records)
    old = pd.read_csv(V6 / "release/mechanisms.csv", dtype={"seed": str})
    base = old[(old.model == "B3") & (old.level == "system")]
    for row in df[(df.arm == "Z") & (df.noise == "both")].itertuples():
        direction = "legal_step_both" if row.task == "step" else row.direction
        subset = base[
            (base.seed == row.seed)
            & (base.task == row.task)
            & (base.direction == direction)
        ]
        assert len(subset) == 1, (row.task, direction)
        for k in prev.FIELDS:
            assert abs(subset[k].item() - getattr(row, k)) < 1e-10, (row.task, k)
    write(
        ROOT / "mechanisms.json", dict(seconds=time.monotonic() - start, verified=True)
    )
    print("complete")


if __name__ == "__main__":
    run()
