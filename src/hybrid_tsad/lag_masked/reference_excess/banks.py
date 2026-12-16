"""Produce the locked scores. No target labels or known sender/receiver enter a system score."""

import sys
import time
import numpy as np
import pandas as pd
import torch

from ..conditional_validity import common as cv
from ..model import evaluation_masks
from .extract import startup, locked, saved, split, model
from .common import BANK, OLD, OUT, SHARD, config, cut, subjects, table, write, describe
from .score import relation, combined

PROFILES = ("Time", "Uniform", "Excess", "R0", "Rnew", "E-S")
STAGES = ("local", "system")


def read_bank(task, panel, seed):
    n = f"score_{panel}_{task}_{seed}"
    with cv.bank(n) as z:
        s = {k: z[k].astype(float) for k in ("Time", "Uniform", "E-S")}
    with np.load(BANK / f"{n}.npz") as f:
        s.update(dict(f))
    return s


def make_real(worker, n):
    locked()
    rows = []
    for task in subjects()[worker::n]:
        a, b, panels = cv.axis(task)
        xs = []
        ys = []
        for row in cv.entries(task):
            name = row["file"]
            p = OUT / "fields" / (name + "_u.npy")
            assert cv.digest(p) == cv.read(p.with_name(name + ".json"))["system_sha"]
            u = np.load(p)
            x = cv.bank(name)
            cv.close(x, u[:, 0], 2e-5)
            xs.append(x)
            ys.append(u[:, 1])
        old, new = np.concatenate(xs), np.concatenate(ys)
        assert old.shape == new.shape == (b - a, 4)
        for panel, (start, stop) in panels.items():
            if panel != "public" and not (
                panel == "query" and (task == "PSM" or task.startswith("machine"))
            ):
                continue
            sl = slice(start - a, stop - a)
            for seed in cv.SEEDS:
                p, h = config(seed), cv.cfg(seed)
                key = f"score_{panel}_{task}_{seed}"
                if key in cv.index():
                    meta = cv.index()[key]
                    assert meta["model"] == p["model"] and meta["input"] == row["input"]
                    assert start == meta["start"] and stop == meta["stop"]
                    with cv.bank(key) as z:
                        t = z["Time"].astype(float)
                        err = cv.close(combined(t, old[sl], h), z["Uniform"], 1e-9)
                    ref = meta["sha"]
                else:
                    # SKAB segments with only one class were scored but have no ranking bank.
                    from .. import generic_structure as gs

                    seg = pd.read_csv(OUT / "tables" / "segments.csv").iloc[
                        int(task[3:])
                    ]
                    assert task.startswith("sk_") and seg.scored and not seg.ranked
                    root = gs.folder("real", "Time", seed) / "banks/GenericS"
                    path = root / (task + ".npz")
                    meta = cv.read(path.with_suffix(".json"))
                    ref = cv.digest(path)
                    assert (
                        meta["sha"] == ref
                        and meta["input"] == row["input"]
                        and meta["model"] == p["model"]
                    )
                    assert meta["start"] == start and meta["panels"][panel] == [
                        start,
                        stop,
                    ]
                    t = np.load(path)["values"][:, 0].astype(float)
                    err = None
                new_values = combined(t, new[sl], p)
                assert (
                    new_values.shape == (stop - start,)
                    and np.isfinite(new_values).all()
                )
                dst = BANK / (key + ".npz")
                sha = cv.archive(dst, Excess=new_values)
                rows.append(
                    dict(
                        task=task,
                        panel=panel,
                        seed=seed,
                        start=start,
                        stop=stop,
                        model=p["model"],
                        parent=ref,
                        uniform_error=err,
                        ranking=err is not None,
                        sha=sha,
                        config=cv.digest(OUT / "config" / f"{seed}.json"),
                    )
                )
        print(task, b - a, flush=True)
    table(f"real_scores_{worker}", rows, SHARD)


@torch.inference_mode()
def time_channels(net, x):
    # Mirror relation_evidence_syn.score(), including the order of reductions.
    masks = evaluation_masks(8, "cuda")
    result = []
    for j in range(0, len(x), 128):
        z = torch.as_tensor(x[j : j + 128], device="cuda", dtype=torch.float32)
        v = [
            net(z, h[None].expand(len(z), -1, -1), loss=False)["local"][:, :, -1, -1]
            for h in masks
        ]
        result.append(torch.stack(v).mean(0).cpu().numpy())
    return np.concatenate(result)


def references(tag, seed, k):
    path = OLD / "mechanism" / f"controlled{seed}_{k}.npz"
    with np.load(path) as z:
        return (
            np.concatenate([z["normal"][None], z["weak"]]) if tag == "weak" else z[tag]
        )


def syn_pack(seed, net, tag, k):
    key = f"{tag}_{k}"
    with np.load(OUT / "inputs" / (key + ".npz")) as a:
        x = a["x"]
        order = a["order"]
    cells, n = x.shape[:2]
    packed, u = saved(key)
    assert len(packed) == len(u) == cells * n
    timed = tag in ["timing3", "cal", "weak_new"]
    if timed:
        channel = time_channels(net, x.reshape(-1, 192, 8))
        # The unknown-location result is finished before gathering the diagnostic receiver.
        sys = channel.mean(1)
        t = np.stack(
            [channel[np.arange(len(sys)), np.tile(order[:, 4], cells)], sys], -1
        ).reshape(cells, n, 2)
        old = None
    else:
        old = references(tag, seed, k)
        t = old[:, :, 0, :]
    p, h = config(seed), cv.cfg(seed)
    v = split(packed)
    out = []
    for i, (which, conf) in enumerate([("old", h), ("new", p)]):
        f = v[which].reshape(cells, n, 5, 8, 4).mean(2)
        level = np.stack(
            [f[:, np.arange(n), order[:, 4], :], np.sqrt((f**2).mean(2))], 2
        )
        cv.close(level[:, :, 1], u[:, i].reshape(cells, n, 4), 2e-5)
        out.append(relation(level, conf))
    r0, r = out
    parent = t + h["k"] * r0
    new = t + p["k"] * r
    err = 0.0
    if old is not None:
        err = cv.close(parent, old[:, :, 5, :], 2e-5)
        parent = old[:, :, 5, :]
    scores = dict(Time=t, Uniform=parent, Excess=new, R0=r0, Rnew=r)
    if old is not None:
        scores["E-S"] = old[:, :, 4, :]
    assert all(np.isfinite(f).all() for f in scores.values())
    return scores, err


def make_syn(seed):
    startup()
    locked()
    net = model(seed)
    ledger = []

    def record(tag, k):
        path = BANK / f"syn_{seed}_{tag}_{k}.npz"
        start = time.perf_counter()
        d, err = syn_pack(seed, net, tag, k)
        sha = cv.archive(path, **d)
        ledger.append(
            dict(
                seed=seed,
                batch=tag,
                stratum=k,
                n=d["Time"].size // 2,
                sha=sha,
                forward=tag in ["timing3", "weak_new", "cal"],
                max_error=err,
                seconds=time.perf_counter() - start,
            )
        )
        return d

    pieces = [record("cal", k) for k in range(6)]
    threshold = {
        name: cut(np.concatenate([p[name][0] for p in pieces])) for name in pieces[0]
    }
    with np.load(OLD / "mechanism" / f"controlled{seed}_0.npz") as z:
        cv.close(threshold["Time"], z["cut"][0], 2e-5)
        cv.close(threshold["Uniform"], z["cut"][5], 2e-5)
        threshold["Time"] = z["cut"][0]
        threshold["Uniform"] = z["cut"][5]
        threshold["E-S"] = z["cut"][4]
    write(
        OUT / "config" / f"synthetic_{seed}.json",
        {k: v.tolist() for k, v in threshold.items()},
    )
    for k in range(6):
        for tag in ("timing0", "timing1", "timing2", "weak", "timing3", "weak_new"):
            record(tag, k)
        print(seed, k, flush=True)
    table(f"syn_scores_{seed}", ledger, SHARD)


def merge():
    def group(pattern):
        return pd.concat(
            [pd.read_csv(p) for p in sorted(SHARD.glob(pattern + ".csv"))],
            ignore_index=True,
        )

    real = group("real_scores_*")
    syn = group("syn_scores_*")
    assert len(real) == (67 + 29) * 3 and real.ranking.sum() == 279
    assert len(syn) == 126
    table("real_scores", real.sort_values(["task", "panel", "seed"]))
    table("synthetic_scores", syn.sort_values(["batch", "stratum", "seed"]))
    records = []
    for p in sorted((OUT / "fields").glob("*.json")):
        rec = cv.read(p)
        records.append(rec)
    assert len(records) == 128 + 42 + 7
    table("extraction", records)
    for p in sorted(BANK.glob("*.npz")):
        if p.name.startswith(("score_", "syn_")):
            assert cv.digest(p) in set(real.sha) | set(syn.sha)
    write(
        OUT / "sealed.json",
        {
            x: describe(OUT / "tables" / (x + ".csv"))
            for x in ("synthetic_scores", "real_scores", "extraction")
        },
    )
    print("Locked", len(real), len(syn), len(records))


if __name__ == "__main__":
    if sys.argv[1] == "real":
        make_real(*map(int, sys.argv[2:]))
    elif sys.argv[1] == "syn":
        make_syn(int(sys.argv[2]))
    elif sys.argv[1] == "seal":
        merge()
    else:
        raise ValueError(sys.argv)
