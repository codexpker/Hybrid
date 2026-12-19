"""Matched generated panels. Receiver identities used only after scoring."""

import ctypes, subprocess, multiprocessing as mp, time
from collections import defaultdict
import numpy as np
import pandas as pd
from ..tf_pool import mechanisms as old
from ..lag_masked.time_visibility.ledger import named
from ..lag_masked.guided_synthetic import STRATA
from .plan import ROOT, SRC, ARMS, PARENTS, SEEDS, read, write, digest
from .real import OUT, gate, cutoffs, save, combine, MEAN, ABLATE
from .effects import estimates, attributes

FIELDS = old.FIELDS + ["shared_fpr", "shared_tpr"]
MAIN = [p + "." + a for p in (*PARENTS, "off.B", "off.D") for a in ("Z", *ARMS)]
JOINT = ["joint." + m for m in MAIN if not m.startswith("off.")]
MODELS = MAIN + JOINT + ABLATE + ["W", "W1", "B2", "own"]
BANKS = ["historical", "confirm", "new"]
PATHS = ["raw", "swap", "sync", "legacy"]


def setup():
    global DATA, U, W, M, COLS, ALT, INDEX
    so = ROOT / "paired.so"
    subprocess.run(
        [
            "g++",
            "-shared",
            "-fPIC",
            "-O3",
            str(SRC.parent / "tf_pool/paired.cpp"),
            "-o",
            str(so),
        ],
        check=True,
    )
    old.KERNEL = ctypes.CDLL(str(so)).paired
    old.KERNEL.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    old.KERNEL.restype = None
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
    errors = {}
    for k in SEEDS:
        d = ROOT / "scores" / str(k) / "controlled"
        doc = read(d / "done.json")
        assert digest(d / "bank.npz") == doc["sha"]
        if k == 2025:
            COLS = doc["names"]
            ALT = doc["alternate"]
        assert COLS == doc["names"] and ALT == doc["alternate"]
        with np.load(d / "bank.npz") as bank:
            data = DATA[k] = dict(bank)
        prior = old.folder(k)
        meta = read(prior / "controlled.json")
        assert meta["sha"] == digest(prior / "controlled.npz")
        with np.load(prior / "controlled.npz") as z:
            assert np.array_equal(z["labels"], data["labels"])
            for token, prev in [("W", "W"), ("W1", "W1"), ("Z0.Z", "B3"), ("B2", "B2")]:
                p = meta["names"].index(prev)
                i = COLS.index(token)
                diffs = []
                for s in range(6):
                    for name in ("historical", "confirm"):
                        for j, n in enumerate(
                            [8] if name == "historical" else [8, 6, 12]
                        ):
                            x = data[f"{name}_{s}"][[0, j * 2 + 1, j * 2 + 2], :, i]
                            diffs.append(abs(x - z[f"{name}{n}_{s}"][p, :, :, 0]).max())
                    for b in range(3):
                        diffs.append(
                            abs(
                                data[f"t_old_{s}_{b}"][..., i]
                                - z[f"t{s}_{b}"][p, :, :, 0]
                            ).max()
                        )
                errors[f"{k}/{token}"] = float(max(diffs))
                assert max(diffs) < 0.002, errors
        for name, x in data.items():
            if name == "labels" or name.startswith("receiver_"):
                assert np.array_equal(x, DATA[2025][name])
            elif not name.startswith("swap_"):
                for m in ["W", "W1"]:
                    np.testing.assert_array_equal(
                        x[..., COLS.index(m)], DATA[2025][name][..., COLS.index(m)]
                    )
    INDEX = defaultdict(list)
    for i, (pos, sign, task, cell) in enumerate(DATA[2025]["labels"]):
        group = INDEX[task, cell, int(sign)]
        assert len(group) == int(pos)
        group.append(i)
    return errors


def one(arg):
    seed, model = arg
    data = DATA[seed]
    col = COLS.index(model)
    cut, _, low = cutoffs(seed, model)
    rows = []
    dist = {}
    diagnostics = []

    def pair(task, direction, p, w, s=-1, bank=-1, path="raw", correct=None):
        key = (task, direction, path)
        den = 1 if s < 0 else 6 if bank < 0 else 18
        a, b = p
        v = old.bootstrap(p, w, cut)
        if cut != low:
            extra = np.stack(
                [
                    w @ ((x > low).reshape(-1, w.shape[1]).mean(axis=0)) / w.shape[1]
                    for x in p
                ],
                1,
            )
        else:
            extra = v[:, 4:6]
        v = np.column_stack([v, extra])
        if correct is not None:
            v = np.column_stack([v, w @ correct.astype(float) / w.shape[1]])
        if key not in dist:
            dist[key] = np.zeros_like(v)
        dist[key] += v / den
        lag, sigma = STRATA[s] if s >= 0 else (0, 0)
        fields = FIELDS + ["both_correct"]
        rows.append(
            dict(
                seed=seed,
                model=model,
                task=task,
                direction=direction,
                path=path,
                lag=lag,
                sigma=sigma,
                bank=bank,
                n=w.shape[1],
                normal=a.mean(),
                edited=b.mean(),
                gap=b.mean() - a.mean(),
                win=(b > a).mean() if b.size == a.size else np.nan,
                **dict(zip(fields, v[0])),
            )
        )

    def diagnostic(name, x, task, cells, s, bank):
        if model not in MAIN or model.startswith("off."):
            return
        ids = data["receiver_" + name]
        for i, cell in enumerate(cells):
            t = x[i] if i is not None else x
            row = dict(
                seed=seed,
                model=model,
                task=task,
                cell=cell,
                stratum=s,
                bank=bank,
                score=t[:, col].mean(),
                own=t[:, COLS.index("own")].mean(),
                W=t[:, COLS.index("W")].mean(),
            )
            for f in [
                "positive",
                "zero",
                "lagBand0",
                "lagBand1",
                "lagBand2",
                "lagBand3",
                "joint",
            ]:
                row[f] = t[:, COLS.index(f + "." + model)].mean()
            if model[0] in "BD":
                drop = t[
                    :, [COLS.index("drop" + str(j) + "." + model) for j in range(8)]
                ]
                val = drop[np.arange(len(t)), ids]
                row.update(
                    receiver=val.mean(),
                    other=((drop.sum(1) - val) / 7).mean(),
                    delta=(t[:, col] - t[:, COLS.index("off." + model)]).mean(),
                )
            diagnostics.append(row)

    for s in range(6):
        for prefix in BANKS:
            name = f"{prefix}_{s}"
            x = data[name]
            cells = ["normal", "+8", "-8", "+6", "-6", "+12", "-12"][: len(x)]
            diagnostic(name, x, prefix, cells, s, -1)
            for j, n in enumerate([8] if prefix == "historical" else [8, 6, 12]):
                samples = x[[0, j * 2 + 1, j * 2 + 2], :, col].astype(float)
                for direction, p in named(samples, "weak").items():
                    pair(prefix + str(n), direction, p, W[x.shape[1]][s], s)
        for bank in range(3):
            for label in ("old", "new"):
                key = f"t_{label}_{s}_{bank}"
                task = "timing_" + label
                diagnostic(key, data[key], task, ["EE", "LL", "EL", "LE"], s, bank)
                for path in PATHS:
                    alt = (path + "." if path in ("sync", "legacy") else "") + model
                    if path != "raw" and (alt not in ALT or model not in MAIN):
                        continue
                    t = (
                        data[key][..., col]
                        if path == "raw"
                        else data["swap_" + key][..., ALT.index(alt)]
                    ).astype(float)
                    for direction, p in named(t, "timing").items():
                        if path != "raw" and direction.startswith("g"):
                            continue
                        both = (
                            (t[2] > t[1]) & (t[3] > t[0])
                            if direction == "both"
                            else None
                        )
                        pair(task, direction, p, M[bank], s, bank, path, both)
    v = data["ctrl"][:, col].astype(float)
    for task, cells, items in [
        ("ramp", "NJRD", ["D-J", "R-J", "R-N", "D-N", "J-N"]),
        ("shift", "RJ", ["R-J"]),
        ("step", ["normal", "legal_step"], ["legal_step"]),
    ]:
        signs = [1, -1] if task != "step" else [0]
        sets = {c: np.stack([v[INDEX[task, c, s]] for s in signs]) for c in cells}
        for item in items:
            a, b = (
                (sets["normal"], sets["legal_step"])
                if task == "step"
                else (sets[item[-1]], sets[item[0]])
            )
            for label, part in [("both", slice(None))] + (
                [("positive", 0), ("negative", 1)] if task != "step" else []
            ):
                pair(task, item + "_" + label, (a[part], b[part]), U)
    print(seed, model, flush=True)
    return arg, rows, dist, diagnostics


def aggregate(dist):
    intervals = []
    effects = []
    for task, direction, path in sorted(set(key for t in dist.values() for key in t)):
        key = task, direction, path
        for seed in (*SEEDS, MEAN):
            group = (2026, 2027) if seed == MEAN else (seed,)
            sub = {
                m: sum(dist[k, m][key] for k in group) / len(group)
                for m in MODELS
                if key in dist[2025, m]
            }
            for i, metric in enumerate(
                (FIELDS + ["both_correct"])[: next(iter(sub.values())).shape[1]]
            ):
                arrays = {m: v[:, i] for m, v in sub.items()}
                for m, x in list(arrays.items()):
                    base = dict(
                        seed=seed,
                        task=task,
                        direction=direction,
                        path=path,
                        metric=metric,
                        model=m,
                    )
                    intervals.append(dict(**base, reference="self", **estimates(x)))
                    if m in MAIN and path != "raw":
                        y = sum(
                            dist[k, m][task, direction, "raw"][:, i] for k in group
                        ) / len(group)
                        intervals.append(
                            dict(**base, reference="raw", **estimates(x - y))
                        )
                if path != "raw":
                    continue
                # Complete estimates for all strata. Factorial inference for the main tasks,
                # directional AUC, legal-change alarm rates and the matched thresholds.
                primary = (direction == "both" or direction in ("hEL", "hLE")) and (
                    task.endswith("8") or task.startswith("timing")
                )
                if (
                    primary
                    or metric in ("auc", "tpr_at", "both_correct")
                    or (
                        task in ("ramp", "shift", "step") and direction.endswith("both")
                    )
                ):
                    for domain, mode in [
                        ("source", "public"),
                        ("PSM", "query"),
                        ("SMD", "query"),
                    ]:
                        rows = attributes(
                            arrays,
                            domain,
                            seed,
                            metric,
                            mode,
                            task=task,
                            cut="low" if metric.startswith("shared") else "own",
                        )
                        effects.extend(dict(**r, direction=direction) for r in rows)
    save("control_interval", intervals)
    pd.DataFrame(effects).to_csv(
        OUT / "control_effect.csv.gz",
        index=False,
        float_format="%.17g",
        compression={"method": "gzip", "compresslevel": 4, "mtime": 0},
    )


def run():
    stamp = gate()
    start = time.time()
    errors = setup()
    rows = []
    dist = {}
    diag = []
    args = [(k, m) for m in MODELS for k in SEEDS]
    with mp.get_context("fork").Pool(22) as pool:
        for arg, records, draws, d in pool.imap_unordered(one, args):
            dist[arg] = draws
            rows.extend(records)
            diag.extend(d)
    frame = pd.DataFrame(rows).sort_values(
        ["model", "seed", "task", "path", "direction", "lag", "sigma", "bank"]
    )
    save("strata", frame)
    save(
        "controlled_graph",
        pd.DataFrame(diag).sort_values(
            ["seed", "model", "task", "cell", "stratum", "bank"]
        ),
    )
    keys = ["model", "task", "direction", "path"]
    summary = (
        frame.drop(columns=["lag", "sigma", "bank"])
        .groupby(["seed", *keys], as_index=False)
        .mean(numeric_only=True)
    )
    save("mechanisms", combine(summary, keys))
    save(
        "noise",
        combine(
            frame[frame.sigma > 0]
            .drop(columns=["lag", "bank"])
            .groupby(["seed", *keys, "sigma"], as_index=False)
            .mean(numeric_only=True),
            [*keys, "sigma"],
        ),
    )
    aggregate(dist)
    write(
        OUT / "controlled.json",
        dict(
            seal=stamp,
            start=start,
            seconds=time.time() - start,
            checks=errors,
            models=MODELS,
        ),
    )


if __name__ == "__main__":
    run()
