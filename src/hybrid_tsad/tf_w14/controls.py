"""Recompute V13 generated tasks on exactly its grouped seeds and synchronous draws."""

import multiprocessing as mp
from collections import defaultdict
import numpy as np
import pandas as pd
from .plan import p, ROOT, SEEDS
from .model import VAR
from .common import start, finish, kernel, save, ci, combine, columns, thresholds, old
from ..lag_masked.time_visibility.ledger import named

FIELDS = old.FIELDS + ["win", "ties", "both_correct"]


def setup():
    global DATA, W, M, U, INDEX
    kernel("mechanisms")
    rng = np.random.default_rng(121804)

    def draw(n):
        return np.vstack(
            [np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=1000)]
        ).astype("i")

    U = draw(256)
    for _ in range(6):
        draw(1024)
    W = [draw(2048) for _ in range(6)]
    rng = np.random.default_rng(121800)
    M = [draw(96) for _ in range(3)]
    DATA = [dict(np.load(ROOT / f"controlled{k}.npz")) for k in SEEDS] + [
        dict(np.load(ROOT / "local.npz"))
    ]
    INDEX = defaultdict(list)
    labels = np.load(p.ROOT / "scores/2025/controlled/bank.npz")["labels"]
    for i, (pos, sign, task, c) in enumerate(labels):
        group = INDEX[task, c, int(sign)]
        assert len(group) == int(pos)
        group.append(i)


def runone(job):
    seed, name, j, col = job
    data = DATA[j]
    cut = thresholds(int(seed) if seed != "shared" else 2025)[
        name.removeprefix("local.")
    ]
    out = {}
    rows = []

    def pair(task, sign, path, pair, w, layer=-1, bank=-1, correct=None):
        a, b = pair
        key = (task, sign, path)
        den = 1 if layer < 0 else 6 if bank < 0 else 18
        use = w[:1] if seed == "2025" else w
        m = old.bootstrap(pair, use, cut)
        if a.shape == b.shape or a.size == w.shape[1]:
            hit = (b > a) + 0.5 * (b == a)
            tie = b == a
            f = lambda x: x.reshape(-1, w.shape[1]).mean(0)
            ext = use @ np.stack([f(hit), f(tie)], 1) / w.shape[1]
        else:
            ext = np.full((len(m), 2), np.nan)
        strict = (
            use @ correct.astype(float) / w.shape[1]
            if correct is not None
            else np.full(len(m), np.nan)
        )
        q = np.column_stack([m, ext, strict])
        if key not in out:
            out[key] = np.zeros_like(q)
        out[key] += q / den
        rows.append(
            dict(
                task=task,
                direction=sign,
                path=path,
                seed=seed,
                model=name,
                layer=layer,
                bank=bank,
                **dict(zip(FIELDS, q[0])),
            )
        )

    for i in range(6):
        x = data[f"v13_{i}"][..., col]
        for h, n in enumerate((8, 6, 12)):
            for sign, v in named(x[[0, 2 * h + 1, 2 * h + 2]], "weak").items():
                pair("v13" + str(n), sign, "raw", v, W[i], i)
        for bank in range(3):
            for tag in ["old", "v13"]:
                for path in ["raw", "swap", "sync"]:
                    key = ("" if path == "raw" else path + "_") + f"t_{tag}_{i}_{bank}"
                    t = data[key][..., col]
                    for sign, v in named(t, "timing").items():
                        if sign.startswith("g") and path != "raw":
                            continue
                        both = (t[2] > t[1]) & (t[3] > t[0]) if sign == "both" else None
                        pair("timing_" + tag, sign, path, v, M[bank], i, bank, both)
    v = data["ctrl"][:, col]
    for task, cells, items in [
        ("ramp", "NJRD", ["D-J", "R-J", "R-N", "D-N", "J-N"]),
        ("shift", "RJ", ["R-J"]),
        ("step", ["normal", "legal_step"], ["legal_step"]),
    ]:
        sets = {
            c: np.stack(
                [v[INDEX[task, c, s]] for s in ([0] if task == "step" else [1, -1])]
            )
            for c in cells
        }
        for item in items:
            a, b = (
                (sets["normal"], sets["legal_step"])
                if task == "step"
                else (sets[item[-1]], sets[item[0]])
            )
            for sign, part in [("both", slice(None))] + (
                [] if task == "step" else [("positive", 0), ("negative", 1)]
            ):
                pair(task, item + "_" + sign, "raw", (a[part], b[part]), U)
    return rows, out


def run():
    rec = start("mechanisms")
    setup()
    jobs = list(columns()) + [("shared", "local." + n, 3, i) for i, n in enumerate(VAR)]
    raw = []
    dist = defaultdict(dict)
    with mp.get_context("fork").Pool(16) as pool:
        for (seed, m, _, _), (rows, boot) in zip(jobs, pool.imap(runone, jobs)):
            raw.extend(rows)
            if seed == "2025":
                continue
            for key, x in boot.items():
                dist[key][m] = dist[key].get(m, 0) + x / (1 if seed == "shared" else 2)
    raw = save("control_strata", raw)
    keys = ["task", "direction", "path", "model"]
    means = raw.groupby(keys + ["seed"], as_index=False)[FIELDS].mean()
    main = save("control", combine(means, keys, FIELDS))
    effects = []
    for (task, sign, path), data in dist.items():
        ci(data, FIELDS, dict(task=task, direction=sign, path=path), effects)
    save("control_interval", effects)
    ref = pd.read_csv(p.OUT / "mechanisms.csv.gz", float_precision="round_trip")
    for arm, model in [("Z0.Old", "Z0"), ("F.Old", p.F)]:
        a = main[main.model == arm].merge(
            ref[ref.model == model],
            on=["task", "direction", "path", "seed"],
            validate="1:1",
        )
        assert len(a) == len(main[main.model == arm])
        for metric in old.FIELDS + ["both_correct"]:
            err = (a[metric + "_x"] - a[metric + "_y"]).abs().max()
            print(arm, metric, err, flush=True)
            assert err < 1e-10
    finish(rec)


if __name__ == "__main__":
    run()
