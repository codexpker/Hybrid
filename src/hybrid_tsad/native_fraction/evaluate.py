"""Label-blind bank production and compact target-state fitting."""

import fcntl
import json
import time
from functools import lru_cache

import numpy as np
import torch

from .adapt import terms, update
from .model import FractionalDensity, nll
from .train import ROOT, W, ARMS, batches, normal_groups, digest, write
from ..left_smd28_author import bindings


def matrix():
    tasks = ["PSM", "SWAT", *sorted(bindings(W))]
    jobs = []
    for seed in (2025, 2026, 2027):
        for task in tasks:
            jobs.extend(
                (task, arm, seed, "Z") for arm in ("adaptive", "time", "fourier")
            )
            jobs.extend((task, "adaptive", seed, n) for n in ("N_fresh", "N_source"))
            if task in ("PSM", "SWAT") and seed == 2025:
                jobs.extend((task, arm, seed, "Z") for arm in ARMS[3:])
            if seed == 2025:
                jobs.append((task, "adaptive", seed, "random_F"))
    return jobs


@lru_cache(5)
def load(arm, seed, domain, init):
    torch.manual_seed(seed)
    model = FractionalDensity(arm).cuda().eval()
    parent = None
    if init != "random":
        path = ROOT / "models" / domain / f"{arm}_{seed}_{init}" / "selected.pt"
        receipt = json.loads((path.parent / "receipt.json").read_text())
        parent = digest(path)
        assert parent == receipt["sha256"]
        model.load_state_dict(torch.load(path, weights_only=True))
    return model, parent


@lru_cache(1)
def source_groups():
    return normal_groups("source")["fit"]


@lru_cache(5)
def replay(arm, seed, init):
    m, _ = load(arm, seed, "source", init)
    rng = np.random.default_rng(88013)
    bank = [[], []]
    for _ in range(8):
        for j, x in enumerate(batches(source_groups(), rng, 32)):
            bank[j].append(m(x)[0].cpu().numpy())
    return [np.concatenate(rows) for rows in bank]


@torch.no_grad()
def run(task, arm, seed, mode, dest):
    tic = time.monotonic()
    root = ROOT / "inputs" / task
    ident = json.loads((root / "identity.json").read_text())
    if mode == "random_F" and not ident["eligible"]:
        write(dest / "skip.json", {"reason": "no eligible support"})
        return
    domain = task if task in ("PSM", "SWAT") else "SMD"
    init = {
        "N_fresh": "fresh",
        "N_source": "source",
        "Z": "fresh",
        "random_F": "random",
    }[mode]
    net, parent = load(arm, seed, domain if mode.startswith("N") else "source", init)
    x = torch.from_numpy(np.load(root / "numeric.npy")).cuda()
    start, end = ident["panels"]["public"]
    qa, qb = ident["panels"]["query"]
    origin = ident["origin"]
    plans = dict(np.load(root / "plan.npz"))
    modes = []
    if arm == "adaptive" and mode == "Z":
        modes = ["U"] + (["F", "normal_support"] if ident["eligible"] else [])
    elif mode == "random_F":
        modes = ["F"]
    coeff = {}
    curves = {}
    offs = torch.arange(-71, 1, device="cuda")

    def extract(ids):
        ix = torch.as_tensor(ids - origin, device="cuda")
        return net(x[ix[:, None] + offs])[0]

    adaptation_seconds = 0.0
    if modes:
        fit_start = time.monotonic()
        keys = ["u"] if modes == ["U"] else ["copy", "negative", "positive"]
        if "U" in modes and "u" not in keys:
            keys.append("u")
        ids = np.unique(np.concatenate([plans[k].ravel() for k in keys]))
        features = np.concatenate(
            [
                extract(v).cpu().numpy()
                for v in np.array_split(ids, int(np.ceil(len(ids) / 256)))
            ]
        )
        for k in keys:
            plans[k] = np.searchsorted(ids, plans[k])
        ref = replay(arm, seed, init)
        for sub in modes:
            coeff[sub], curves[sub] = update(features, plans, ref, sub)
        adaptation_seconds = time.monotonic() - fit_start
    data = {k: [] for k in modes}
    if mode != "random_F":
        data[mode] = []
    lo, hi = (
        (qa, qb)
        if mode == "random_F"
        else (start, max(end, qb) if mode == "Z" else end)
    )
    for low in range(lo, hi, 256):
        stop = min(hi, low + 256)
        feats = extract(np.arange(low, stop))
        if mode != "random_F":
            point = nll(feats).amax(-1).cpu().numpy()
            if low < end:
                data[mode].append(point[: min(stop, end) - low])
            if mode == "Z" and stop > qa and low < qb:
                data.setdefault("Z_query", []).append(
                    point[max(0, qa - low) : min(stop, qb) - low]
                )
        if modes and stop > qa and low < qb:
            subset = feats[max(0, qa - low) : min(stop, qb) - low].cpu().numpy()
            for sub in modes:
                data[sub].append(terms(subset, coeff[sub], "score"))
    arrays = {k: np.concatenate(v) for k, v in data.items()}
    for k, v in arrays.items():
        assert np.isfinite(v).all() and len(v) == (
            qb - qa if k in modes or k == "Z_query" else end - start
        )
    np.savez_compressed(dest / "scores.npz", **arrays)
    write(
        dest / "bank.json",
        dict(
            task=task,
            arm=arm,
            seed=seed,
            mode=mode,
            parent=parent,
            panels=ident["panels"],
            input_identity=ident,
            sha256=digest(dest / "scores.npz"),
            coeff={k: v.tolist() for k, v in coeff.items()},
            curves=curves,
            adaptation_and_fit_features_seconds=adaptation_seconds,
            seconds=time.monotonic() - tic,
        ),
    )
    print(task, arm, seed, mode, round(time.monotonic() - tic, 2), flush=True)


def worker():
    # Advisory locks release automatically on interruption. Only complete receipts count.
    for task, arm, seed, mode in matrix():
        dst = ROOT / "banks" / task / f"{arm}_{seed}_{mode}"
        dst.mkdir(parents=True, exist_ok=True)
        with (dst / "worker.lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (dst / "bank.json").exists() or (dst / "skip.json").exists():
                continue
            run(task, arm, seed, mode, dst)


if __name__ == "__main__":
    worker()
