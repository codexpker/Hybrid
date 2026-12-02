"""Sealed input, mean adaptation and score-bank entry point. Labels live in the evaluator."""

import sys
import json
import time
import fcntl
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .train import ROOT, write, batches, digest
from .reference_model import OUT, parent
from .revision_tail import groups, evidence
from .reference_score import features, calibrated, score, adapt, local, pool
from .revision_metrics import measure


@lru_cache(3)
def replay(seed):
    net, _ = parent("full", seed)
    rng = np.random.default_rng(88013)
    banks = [[], []]
    for _ in range(8):
        for i, x in enumerate(batches(groups("source")["fit"], rng, 32)):
            banks[i].append(features(net, x, True))
    return [np.concatenate(b) for b in banks]


def run(path, inp, v, seed, mode):
    tic = time.monotonic()
    ident = json.loads((inp / "identity.json").read_text())
    domain = (
        ("SMD" if inp.name.startswith("machine") else inp.name)
        if mode == "N"
        else "source"
    )
    init = "source" if mode == "N" else "fresh"
    net, sha = parent(v, seed, domain, init)
    ref = calibrated(v, seed, domain, init)
    values = torch.from_numpy(np.load(inp / "numeric.npy")).cuda()
    offsets = torch.arange(-71, 1, device="cuda")

    def extract(ends, rich=False):
        ix = torch.as_tensor(ends - ident["origin"], device="cuda")
        return features(net, values[ix[:, None] + offsets], rich)

    public = ident["panels"]["public"]
    query = ident["panels"]["query"]
    weights = {}
    if mode == "adapt":
        plan = dict(np.load(inp / "plan.npz"))
        keys = [k for k in plan if k != "weights"]
        ends = np.unique(np.concatenate([plan[k].ravel() for k in keys]))
        f = np.concatenate(
            [
                extract(chunk, True)
                for chunk in np.array_split(ends, int(np.ceil(len(ends) / 256)))
            ]
        )
        for k in keys:
            plan[k] = np.searchsorted(ends, plan[k])
        for use in ["U", "ordinary", "replay"] + (
            ["F", "normal_support"] if ident["eligible"] else []
        ):
            weights[use] = adapt(f, plan, replay(seed), use, ref)
    lo, hi = (
        query
        if weights
        else (public[0], max(public[1], query[1]) if mode == "Z" else public[1])
    )
    banks = {}
    for a in range(lo, hi, 256):
        b = min(a + 256, hi)
        f = extract(np.arange(a, b), bool(weights))
        if weights:
            for method, w in weights.items():
                banks.setdefault(method + "_query", []).append(score(f, w, ref))
        else:
            outputs = {"one": pool(local(f, ref))}
            if v == "full" and mode == "Z":
                outputs["nll"] = ((f[..., 0] - f[..., 3]) / 16 + f[..., 4]).max(1)
                outputs["two"] = evidence(f, np.zeros(4), ref)
            for panel, (start, stop) in ident["panels"].items():
                if panel == "query" and mode != "Z":
                    continue
                left, r = max(a, start), min(b, stop)
                if left < r:
                    for k, s in outputs.items():
                        banks.setdefault(f"{mode}_{k}_{panel}", []).append(
                            s[left - a : r - a]
                        )
    banks = {k: np.concatenate(z) for k, z in banks.items()}
    for k, s in banks.items():
        left, r = ident["panels"][k.rsplit("_", 1)[1]]
        assert len(s) == r - left and np.isfinite(s).all()
    np.savez_compressed(path / "scores.npz", **banks)
    write(
        path / "receipt.json",
        dict(
            task=inp.name,
            variant=v,
            seed=seed,
            mode=mode,
            input=ident,
            parent=sha,
            bank=digest(path / "scores.npz"),
            calibration=ref,
            weights={k: w.tolist() for k, w in weights.items()},
            seconds=time.monotonic() - tic,
        ),
    )


def worker(stage):
    for seed in (2025, 2026, 2027):
        for inp in sorted((ROOT / "inputs").iterdir()):
            jobs = (
                [("full", "adapt")]
                if stage == "adapt"
                else [
                    (v, "Z")
                    for v in ["full", "old", "protected", "time", "fourier"]
                    + (["anchor"] if seed == 2025 else [])
                ]
                + [("full", "N")]
            )
            for v, mode in jobs:
                domain = (
                    ("SMD" if inp.name.startswith("machine") else inp.name)
                    if mode == "N"
                    else "source"
                )
                init = "source" if mode == "N" else "fresh"
                if (
                    v != "old"
                    and not (
                        OUT / "models" / domain / f"{v}_{seed}_{init}" / "receipt.json"
                    ).exists()
                ):
                    continue
                path = OUT / "banks" / inp.name / f"{v}_{seed}_{mode}"
                path.mkdir(parents=True, exist_ok=True)
                with (path / "lock").open("w") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if not (path / "receipt.json").exists():
                        run(path, inp, v, seed, mode)
                        print(inp.name, v, seed, mode, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "metrics":
        with ProcessPoolExecutor(8) as p:
            list(p.map(measure, sorted((OUT / "banks").glob("*/*/receipt.json"))))
    else:
        worker(sys.argv[1])
