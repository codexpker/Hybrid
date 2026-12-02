"""Workers write sealed banks; CPU evaluator reads labels only after sealing."""

import fcntl
import json
import sys
import time
from functools import lru_cache
import numpy as np
import torch
from .revision import OUT, parent
from .revision_tail import calibrate, evidence, groups
from .train import ROOT as OLD, batches, digest, write
from .adapt import update


@lru_cache(4)
def replay(v, seed, init):
    m, _ = parent(v, seed, "source", init)
    banks = [[], []]
    rng = np.random.default_rng(88013)
    for _ in range(8):
        for i, b in enumerate(batches(groups("source")["fit"], rng, 32)):
            banks[i].append(m(b)[0].cpu().numpy())
    return [np.concatenate(a) for a in banks]


@torch.no_grad()
def run(task, v, seed, mode, path):
    tic = time.monotonic()
    inp = OLD / "inputs" / task
    spec = json.loads((inp / "identity.json").read_text())
    train_domain = task if task in ("PSM", "SWAT") else "SMD"
    dom = train_domain if mode.startswith("N_") else "source"
    init = {"N_source": "source", "N_fresh": "fresh", "random_F": "random"}.get(
        mode, "fresh"
    )
    m, sha = parent(v, seed, dom, init)
    ref = calibrate(v, seed, dom, init)
    x = torch.from_numpy(np.load(inp / "numeric.npy")).cuda()
    offs = torch.arange(-71, 1, device="cuda")

    def extract(ids):
        ix = torch.as_tensor(ids - spec["origin"], device="cuda")
        return m(x[ix[:, None] + offs])[0].cpu().numpy()

    qa, qb = spec["panels"]["query"]
    pa, pb = spec["panels"]["public"]
    coeff = {}
    curves = {}
    if mode in ("adapt", "random_F"):
        plans = dict(np.load(inp / "plan.npz"))
        sub = (
            ["F"]
            if mode == "random_F"
            else (["U", "F", "normal_support"] if spec["eligible"] else ["U"])
        )
        cols = (
            ["u"]
            if sub == ["U"]
            else [
                k for k in plans if k != "weights" and (k != "u" or mode != "random_F")
            ]
        )
        ids = np.unique(np.concatenate([plans[k].ravel() for k in cols]))
        feat = np.concatenate(
            [extract(b) for b in np.array_split(ids, int(np.ceil(len(ids) / 256)))]
        )
        for k in cols:
            plans[k] = np.searchsorted(ids, plans[k])
        for k in sub:
            coeff[k], curves[k] = update(
                feat,
                plans,
                replay(v, seed, init),
                k,
                lambda z, t: evidence(z, t, ref, True),
            )
        lo, hi = qa, qb
    else:
        lo, hi = (pa, max(pb, qb)) if mode == "Z" else (pa, pb)
    scores = {}
    for a in range(lo, hi, 256):
        b = min(a + 256, hi)
        features = extract(np.arange(a, b))
        if coeff:
            for k, t in coeff.items():
                tag = (k if mode != "random_F" else mode) + "_query"
                scores.setdefault(tag, []).append(evidence(features, t, ref))
        else:
            values = {
                "tail": evidence(features, np.zeros(4), ref),
                "raw": (
                    (features[..., 0] - features[..., 3]) / 16 + features[..., 4]
                ).max(-1),
            }
            for k, s in values.items():
                if a < pb:
                    scores.setdefault(mode + "_" + k + "_public", []).append(
                        s[: min(pb, b) - a]
                    )
                if mode == "Z" and a < qb and b > qa:
                    scores.setdefault(mode + "_" + k + "_query", []).append(
                        s[max(0, qa - a) : min(b, qb) - a]
                    )
    scores = {k: np.concatenate(val) for k, val in scores.items()}
    for name, s in scores.items():
        bounds = spec["panels"][name.rsplit("_", 1)[1]]
        assert len(s) == bounds[1] - bounds[0] and np.isfinite(s).all()
    np.savez_compressed(path / "scores.npz", **scores)
    write(
        path / "receipt.json",
        dict(
            task=task,
            variant=v,
            seed=seed,
            mode=mode,
            parent=sha,
            input=spec,
            calibration=ref,
            bank=digest(path / "scores.npz"),
            theta={k: t.tolist() for k, t in coeff.items()},
            curves=curves,
            seconds=time.monotonic() - tic,
        ),
    )


def worker(stage):
    for seed in (2025,) if stage == "dev" else (2025, 2026, 2027):
        for inp in sorted((OLD / "inputs").iterdir()):
            task = inp.name
            spec = json.loads((inp / "identity.json").read_text())
            jobs = [
                (v, "Z") for v in ("old", "scale", "mean", "full", "time", "fourier")
            ]
            if stage != "dev":
                jobs += [("full", mode) for mode in ("N_source", "N_fresh", "adapt")]
                if seed == 2025 and spec["eligible"]:
                    jobs.append(("full", "random_F"))
            for v, mode in jobs:
                path = OUT / "banks" / task / f"{v}_{seed}_{mode}"
                path.mkdir(parents=True, exist_ok=True)
                with (path / "lock").open("w") as f:
                    try:
                        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if (path / "receipt.json").exists():
                        continue
                    run(task, v, seed, mode, path)
                    print(task, v, seed, mode, flush=True)


if __name__ == "__main__":
    worker(sys.argv[1])
