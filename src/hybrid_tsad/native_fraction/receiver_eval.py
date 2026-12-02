"""Label-free scoring and target updates; independent evaluation consumes sealed banks."""

import json
import sys
import time
import fcntl
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .reference_score import local, pool
from .receiver_model import OUT, parent
from .receiver_score import extract, params, stats, update, calibrate
from .train import ROOT, batches, write, digest
from .revision_tail import groups
from .revision_metrics import measure


@lru_cache(6)
def replay(seed, init):
    rng = np.random.default_rng(88013)
    banks = [[], []]
    for _ in range(8):
        for i, x in enumerate(batches(groups("source")["fit"], rng, 32)):
            banks[i].append(extract(x, "endpoint", seed, "source", init))
    return [np.concatenate(b) for b in banks]


def run(path, inp, v, seed, mode):
    tic = time.monotonic()
    ident = json.loads((inp / "identity.json").read_text())
    dom = (
        ("SMD" if inp.name.startswith("machine") else inp.name)
        if mode.startswith("N")
        else "source"
    )
    init = {"N_source": "source", "untrained": "random"}.get(mode, "fresh")
    sha = parent(v, seed, dom, init)[1] if v != "simple" else "normal-FIT-only"
    w = None if v == "simple" else params(v, seed, dom, init)
    ref = calibrate(v, seed, dom, init)
    x = torch.from_numpy(np.load(inp / "numeric.npy")).cuda()
    off = torch.arange(-71, 1, device="cuda")

    def feat(ends):
        return extract(
            x[torch.as_tensor(ends - ident["origin"], device="cuda")[:, None] + off],
            v,
            seed,
            dom,
            init,
        )

    weights = {}
    if mode in ("adapt", "untrained", "budget"):
        plan = dict(np.load(inp / "plan.npz"))
        ks = [k for k in plan if k != "weights"]
        ends = np.unique(np.concatenate([plan[k].ravel() for k in ks]))
        z = np.concatenate(
            [feat(a) for a in np.array_split(ends, int(np.ceil(len(ends) / 256)))]
        )
        for k in ks:
            plan[k] = np.searchsorted(ends, plan[k])
        methods = ["ordinary", "replay", "U"] if mode == "adapt" else ["U"]
        if ident["eligible"]:
            methods += ["F", "normal_support"] if mode == "adapt" else ["F"]
        if mode == "budget":
            methods = ["ordinary32"]
        for m in methods:
            weights[m] = update(z, plan, replay(seed, init), m, w, ref)
    pp, qp = ident["panels"]["public"], ident["panels"]["query"]
    lo, hi = qp if weights else (pp[0], max(qp[1], pp[1]) if mode == "Z" else pp[1])
    banks = {}
    for a in range(lo, hi, 256):
        b = min(a + 256, hi)
        f = feat(np.arange(a, b))
        if weights:
            for m, u in weights.items():
                name = ("fresh_" if mode == "untrained" else "") + m + "_query"
                banks.setdefault(name, []).append(pool(local(stats(f, u), ref)))
        else:
            ss = pool(local(stats(f, w), ref))
            for panel, (start, r) in ident["panels"].items():
                if mode != "Z" and panel != "public":
                    continue
                left, right = max(a, start), min(b, r)
                if left < right:
                    banks.setdefault(mode + "_" + panel, []).append(
                        ss[left - a : right - a]
                    )
    banks = {k: np.concatenate(a) for k, a in banks.items()}
    for k, s in banks.items():
        a, b = ident["panels"][k.rsplit("_", 1)[1]]
        assert len(s) == b - a and np.isfinite(s).all()
    np.savez_compressed(path / "scores.npz", **banks)
    write(
        path / "receipt.json",
        dict(
            task=inp.name,
            input=ident,
            variant=v,
            seed=seed,
            mode=mode,
            parent=sha,
            bank=digest(path / "scores.npz"),
            ref=ref,
            seconds=time.monotonic() - tic,
            weights={k: u.tolist() for k, u in weights.items()},
        ),
    )


def worker(stage):
    for seed in [2025, 2026, 2027]:
        for inp in sorted((ROOT / "inputs").iterdir()):
            jobs = (
                (
                    [(v, "Z") for v in ["endpoint", "history", "time", "fourier"]]
                    + [
                        ("endpoint", "N_source"),
                        ("endpoint", "N_fresh"),
                        ("history", "N_source"),
                    ]
                    + ([("simple", "Z"), ("simple", "N_fresh")] if seed == 2025 else [])
                )
                if stage == "detect"
                else (
                    [("endpoint", "budget")]
                    if stage == "budget"
                    else [("endpoint", "adapt"), ("endpoint", "untrained")]
                )
            )
            for v, mode in jobs:
                domain = (
                    ("SMD" if inp.name.startswith("machine") else inp.name)
                    if mode.startswith("N")
                    else "source"
                )
                init = "source" if mode == "N_source" else "fresh"
                if (
                    v != "simple"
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
        with ProcessPoolExecutor(8) as pool_:
            list(pool_.map(measure, sorted((OUT / "banks").glob("*/*/receipt.json"))))
    else:
        worker(sys.argv[1])
