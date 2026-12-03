"""Evaluate one source version at all endpoints with the original replay/support schedules."""

import hashlib
import json
import math
import sys
from functools import lru_cache
import numpy as np
import torch
from .joint_eval import run
from .joint_collect import main as collect
from .joint_trajectory import likelihoods, SEEDS
from .protected_trajectory import Protected
from .trajectory_gap import OUT
from .revision_tail import groups
from .train import ROOT, batches, digest


@lru_cache(12)
def parent(arm, seed, init):
    m = Protected(seed, init, arm)
    ident = m.parent_sha
    if init == "source":
        path = OUT / "models" / f"{arm}_{seed}"
        sig = json.loads((path / "receipt.json").read_text())
        assert sig["parent"] == ident and sig["sha256"] == digest(path / "selected.pt")
        m.noise.load_state_dict(torch.load(path / "selected.pt", weights_only=True))
        ident += sig["sha256"]
    else:
        ident += "initial_noise_v1"
    return m, hashlib.sha256(ident.encode()).hexdigest()


@lru_cache(6)
@torch.no_grad()
def replay(seed, init):
    m, _ = parent("protected", seed, init)
    rng = np.random.default_rng(88013)
    out = [[], []]
    for _ in range(8):
        for j, x in enumerate(batches(groups("source")["fit"], rng, 32)):
            out[j].append(m.features(x))
    return [torch.cat(v) for v in out]


def controls(x, f):
    n, _, dim = likelihoods(f)
    raw = (
        -2 * torch.log1p(x[:, 64:].square() / 27)
        + math.log(2 / (3 * math.pi * math.sqrt(3)))
    ).sum((1, 2))
    return {"normal_NLL": -n / dim, "raw_background": (raw - n) / dim}


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(OUT, ("protected", "rolling"))
    else:
        g, count = map(int, sys.argv[1:3])
        for arm in ("protected", "rolling"):
            for seed in SEEDS:
                for task in sorted((ROOT / "inputs").iterdir())[g::count]:
                    run(task, arm, seed, "source", sys.modules[__name__])
                    if arm == "protected":
                        run(task, arm, seed, "random", sys.modules[__name__])
