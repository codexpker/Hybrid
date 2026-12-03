"""Train target displacements with frozen source precision and score every fixed panel."""

import json
import sys
import time
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from .peer_state import ARMS, COUNT, OUT, features, initial, norm, predictors, score
from .normal_evidence import update
from .protected_eval import parent
from .joint_trajectory import SEEDS
from .train import ROOT, batches, normal_groups, digest, write
from .target_response_run import normal_data, windows


def source_flat(arm, seed, init):
    if init == "random":
        return initial(seed)
    d = OUT / "models" / f"{arm}_{seed}"
    assert (
        digest(d / "selected.pt")
        == json.loads((d / "receipt.json").read_text())["sha256"]
    )
    return torch.load(d / "selected.pt", map_location="cuda", weights_only=True)


def read(f, flat, v, arm):
    return score(f, flat + v[10:], v[:10], arm)


@lru_cache(6)
def banks(seed, init):
    model, _ = parent("protected", seed, init)
    rng = np.random.default_rng(88013)
    items = [[], []]
    records = normal_groups("source")["fit"]
    for _ in range(8):
        for j, x in enumerate(batches(records, rng, 32)):
            items[j].append(features(model, x))
    return [torch.cat(v) for v in items]


def train(f, plan, flat, arm, seed, init, mode):
    ref = banks(seed, init)
    w = torch.zeros(10 + COUNT, device="cuda")
    vals = torch.cat([read(t, flat, w, arm) for t in ref])
    b = vals.quantile(0.9)
    s = (1.4826 * (vals - vals.median()).abs().median()).clamp_min(1e-5)
    path = torch.empty(
        len(plan["u" if mode in ("replay", "U") else "copy"]), len(w), device="cuda"
    )
    return update(
        f,
        plan,
        seed,
        init,
        mode,
        source_pack=(ref, b, s),
        readout=lambda x, v: read(x, flat, v, arm),
        parameters=len(w),
        regularizer=norm,
        path=path,
    )[0]


def gather(model, data, ends):
    return torch.cat(
        [
            features(model, windows(data, e))
            for e in np.array_split(ends, (len(ends) + 159) // 160)
        ]
    )


@torch.no_grad()
def normal(model, arr, flats, states):
    ends = np.arange(71, len(arr), 72)
    ends = ends[np.linspace(0, len(ends) - 1, min(1024, len(ends)), dtype=int)]
    data = torch.as_tensor(arr, dtype=torch.float32, device="cuda")
    rows = {arm: [] for arm in flats}
    for i in range(0, len(ends), 128):
        f, raw = features(model, windows(data, ends[i : i + 128]), True)
        for arm, flat in flats.items():
            for mode, v in states[arm].items():
                mu, r, _, nll = predictors(f, raw, flat + v[10:], v[:10], arm)
                lev = r.mean(-1)
                rows[arm].append(
                    dict(
                        mode=mode,
                        windows=len(f),
                        level_MAE=float(lev.abs().mean()),
                        level_MSE=float(lev.square().mean()),
                        response_MSE=float(r.var(-1, correction=0).mean()),
                        NLL=float(nll.mean()),
                        shift_MSE=float((raw[5] - r).square().mean()),
                    )
                )
    return rows


def run(task, seed, init):
    inp = ROOT / "inputs" / task
    cfg = json.loads((inp / "identity.json").read_text())
    if init == "random" and not cfg["eligible"]:
        return
    arms = ARMS if init == "source" else ARMS[:2]
    dst = {a: OUT / "banks" / task / f"{a}_{seed}_{init}" for a in arms}
    if all((d / "receipt.json").is_file() for d in dst.values()):
        return
    start = time.monotonic()
    model, sha = parent("protected", seed, init)
    assert (
        digest(inp / "plan.npz") == cfg["plan"]
        and digest(inp / "numeric.npy") == cfg["numeric"]
    )
    data = torch.as_tensor(np.load(inp / "numeric.npy"), device="cuda")
    with np.load(inp / "plan.npz") as z:
        plan = dict(z)
    keys = (["u"] if init == "source" else []) + (
        ["copy", "positive", "negative"] if cfg["eligible"] else []
    )
    ends = np.unique(np.concatenate([plan[k].ravel() for k in keys]))
    f = gather(model, data, ends - cfg["origin"])
    for k in keys:
        plan[k] = np.searchsorted(ends, plan[k])
    flats = {a: source_flat(a, seed, init) for a in arms}
    states = {
        a: ({"Z": torch.zeros(10 + COUNT, device="cuda")} if init == "source" else {})
        for a in arms
    }
    modes = (
        (["U", "replay"] + (["normal_support", "F"] if cfg["eligible"] else []))
        if init == "source"
        else ["F"]
    )
    for a in ARMS[:2]:
        for m in modes:
            states[a][m] = train(f, plan, flats[a], a, seed, init, m)
    del f
    if init == "source":
        fit, select = normal_data(task)
        schedule = np.random.default_rng(92367).integers(71, len(fit), size=(2000, 16))
        ids = np.unique(schedule)
        f = gather(model, torch.as_tensor(fit, dtype=torch.float32, device="cuda"), ids)
        for a in ARMS[:2]:
            states[a]["N"] = train(
                f,
                {"u": np.searchsorted(ids, schedule)},
                flats[a],
                a,
                seed,
                init,
                "replay",
            )
        del f
        diagnostics = normal(model, select, flats, states)
    trained = time.monotonic()
    panels = cfg["panels"]
    saved = {a: {} for a in arms}
    start_ix = (
        min(panels["public"][0], panels["query"][0])
        if init == "source"
        else panels["query"][0]
    )
    stop = (
        max(panels["public"][1], panels["query"][1])
        if init == "source"
        else panels["query"][1]
    )
    for j in range(start_ix, stop, 192):
        hi = min(stop, j + 192)
        f = features(model, windows(data, np.arange(j, hi) - cfg["origin"]))
        for a, flat in flats.items():
            for m, v in states[a].items():
                for panel in ("public", "query") if m == "Z" else ("query",):
                    lo, up = panels[panel]
                    left = max(j, lo)
                    right = min(hi, up)
                    if left >= right:
                        continue
                    key = ("random_" if init == "random" else "") + m + "_" + panel
                    saved[a].setdefault(key, []).append(
                        read(f[left - j : right - j], flat, v, a).cpu().numpy()
                    )
    for a, d in dst.items():
        d.mkdir(parents=True, exist_ok=True)
        arr = {k: np.concatenate(s) for k, s in saved[a].items()}
        for k, s in arr.items():
            lo, up = panels[k.rsplit("_", 1)[1]]
            assert len(s) == up - lo and np.isfinite(s).all()
        np.savez_compressed(d / "scores.npz", **arr)
        torch.save(states[a], d / "displacements.pt")
        if init == "source":
            pd.DataFrame(diagnostics[a]).to_csv(d / "normal.csv", index=False)
        model_dir = OUT / "models" / f"{a}_{seed}"
        write(
            d / "receipt.json",
            dict(
                task=task,
                seed=seed,
                init=init,
                variant="protected_" + a,
                input=cfg,
                parent=sha,
                representation=digest(
                    model_dir / ("selected.pt" if init == "source" else "initial.pt")
                ),
                states=digest(d / "displacements.pt"),
                bank=digest(d / "scores.npz"),
                group_seconds=time.monotonic() - start,
                group_prepare_seconds=trained - start,
            ),
        )
    print(task, seed, init, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    j, n = map(int, sys.argv[1:3])
    tasks = sorted((ROOT / "inputs").iterdir())
    for task, seed in [(t.name, s) for t in tasks for s in SEEDS][j::n]:
        for init in ("source", "random"):
            run(task, seed, init)
