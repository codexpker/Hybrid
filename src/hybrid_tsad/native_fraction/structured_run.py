"""One fixed candidate across public, normal, mixed and support permissions."""

import json
import sys
import time
from functools import lru_cache
import numpy as np
import torch
from .structured_fit import OUT, ARMS, SEEDS, fitted
from .structured_innovation import PARS, pack, evaluate
from .peer_state_run import parent, source_flat, normal_data, windows
from .normal_evidence import update
from .train import ROOT, normal_groups, batches, digest, write


@lru_cache(6)
def replay(seed, init):
    net, _ = parent("protected", seed, init)
    flat = source_flat("peer", seed, init)
    rng = np.random.default_rng(88013)
    ref = [[], []]
    rec = normal_groups("source")["fit"]
    for _ in range(8):
        for j, x in enumerate(batches(rec, rng, 32)):
            ref[j].append(pack(net, flat, x))
    banks = [torch.cat(x) for x in ref]
    w = fitted("adaptive", seed, init)
    s = torch.cat([evaluate(f, w, "adaptive") for f in banks])
    return (
        banks,
        s.quantile(0.9),
        (1.4826 * (s - s.median()).abs().median()).clamp_min(1e-5),
    )


def adapt(f, plan, w, seed, init, mode):
    path = f.new_empty(len(plan["u" if mode == "replay" else "copy"]), PARS)

    def nll(x, d):
        return evaluate(x, w + d, "adaptive", "nll")

    def rank(x, d):
        return evaluate(x, w + d, "adaptive")

    dw, _ = update(
        f,
        plan,
        seed,
        init,
        mode,
        parameters=PARS,
        source_pack=replay(seed, init),
        readout=nll,
        rank_readout=rank,
        path=path,
    )
    return w + dw


def run(task, seed, init):
    inp = ROOT / "inputs" / task
    cfg = json.loads((inp / "identity.json").read_text())
    if init == "random" and not cfg["eligible"]:
        return
    dest = OUT / "banks" / task / f"{seed}_{init}"
    if (dest / "receipt.json").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    tic = time.monotonic()
    net, sha = parent("protected", seed, init)
    flat = source_flat("peer", seed, init)
    assert (
        digest(inp / "numeric.npy") == cfg["numeric"]
        and digest(inp / "plan.npz") == cfg["plan"]
    )
    data = torch.as_tensor(np.load(inp / "numeric.npy"), device="cuda")
    with np.load(inp / "plan.npz") as z:
        plan = dict(z)
    modes = (
        (["replay"] + (["normal_support", "F"] if cfg["eligible"] else []))
        if init == "source"
        else ["F"]
    )
    keys = (["u"] if init == "source" else []) + (
        ["copy", "positive", "negative"] if cfg["eligible"] else []
    )
    ends = np.unique(np.concatenate([plan[k].ravel() for k in keys]))

    def gather(data, ends):
        return torch.cat(
            [
                pack(net, flat, windows(data, ends[j : j + 192]))
                for j in range(0, len(ends), 192)
            ]
        )

    f = gather(data, ends - cfg["origin"])
    for k in keys:
        plan[k] = np.searchsorted(ends, plan[k])
    w = fitted("adaptive", seed, init)
    states = {"Z": w}
    for mode in modes:
        states[mode] = adapt(f, plan, w, seed, init, mode)
    del f
    if init == "source":
        fit, _ = normal_data(task)
        ep = np.random.default_rng(92367).integers(71, len(fit), size=(2000, 16))
        unique = np.unique(ep)
        f = gather(torch.as_tensor(fit, dtype=torch.float32, device="cuda"), unique)
        states["N"] = adapt(
            f, {"u": np.searchsorted(unique, ep)}, w, seed, init, "replay"
        )
        del f
    trained = time.monotonic()
    panels = cfg["panels"]
    qa, qb = panels["query"]
    pa, pb = panels["public"]
    out = {}

    def append(k, v):
        out.setdefault(k, []).append(v.detach().cpu().numpy())

    start = min(pa, qa) if init == "source" else qa
    stop = max(pb, qb) if init == "source" else qb
    ab = {arm: fitted(arm, seed) for arm in ARMS[1:]} if init == "source" else {}
    for j in range(start, stop, 192):
        end = min(stop, j + 192)
        x = windows(data, np.arange(j, end) - cfg["origin"])
        f = pack(net, flat, x)
        if init == "source" and max(pa, j) < min(pb, end):
            sl = slice(max(pa, j) - j, min(pb, end) - j)
            v = f[sl]
            append("Z_public", evaluate(v, w, "adaptive"))
            append("NLL_public", evaluate(v, w, "adaptive", "nll"))
            append("initial_public", evaluate(v, w * 0, "adaptive"))
            for arm, aw in ab.items():
                alt = (
                    pack(net, flat, x[sl], no_edge=True) if arm == "parent_edges" else v
                )
                append(arm + "_public", evaluate(alt, aw, arm))
        if max(qa, j) < min(qb, end):
            sl = slice(max(qa, j) - j, min(qb, end) - j)
            for mode, v in states.items():
                append(
                    ("random_" if init == "random" else "") + mode + "_query",
                    evaluate(f[sl], v, "adaptive"),
                )
    arr = {k: np.concatenate(v) for k, v in out.items()}
    for k, v in arr.items():
        a, b = panels[k.rsplit("_", 1)[1]]
        assert len(v) == b - a and np.isfinite(v).all()
    np.savez_compressed(dest / "scores.npz", **arr)
    write(
        dest / "receipt.json",
        dict(
            task=task,
            init=init,
            seed=seed,
            input=cfg,
            parent=sha,
            variant="structured_innovation",
            source_sha=digest(OUT / "models" / f"adaptive_{seed}" / "selected.pt")
            if init == "source"
            else "zero",
            weights={k: v.tolist() for k, v in states.items()},
            bank=digest(dest / "scores.npz"),
            seconds=time.monotonic() - tic,
            prepare_seconds=trained - tic,
        ),
    )
    print(task, seed, init, flush=True)


if __name__ == "__main__":
    j, n = map(int, sys.argv[1:3])
    for task, seed in [
        (t.name, s) for t in sorted((ROOT / "inputs").iterdir()) for s in SEEDS
    ][j::n]:
        for init in ("source", "random"):
            run(task, seed, init)
