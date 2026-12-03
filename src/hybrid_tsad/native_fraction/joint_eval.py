"""Frozen joint model, fixed replay and support plans. No target labels in this module."""

import json
import math
import sys
import time
from functools import lru_cache
import numpy as np
import torch
from .joint_trajectory import (
    ARMS,
    SEEDS,
    OUT,
    K,
    EPS,
    JointTrajectory,
    likelihoods,
    score,
    marginal_product,
)
from .revision_tail import groups
from .train import batches, ROOT, digest, write


@lru_cache(12)
def parent(arm, seed, init):
    path = OUT / "models" / f"{arm}_{seed}"
    receipt = path / "receipt.json"
    while not receipt.exists():
        time.sleep(2)
    identity = json.loads(receipt.read_text())
    f = path / ("selected.pt" if init == "source" else "initial.pt")
    sha = digest(f)
    assert sha == identity["sha256" if init == "source" else "initial"]
    net = JointTrajectory(arm).cuda().eval()
    net.load_state_dict(torch.load(f, weights_only=True))
    return net, sha


@lru_cache(6)
@torch.no_grad()
def replay(seed, init):
    m, _ = parent("full", seed, init)
    rng = np.random.default_rng(88013)
    source = [[], []]
    for _ in range(8):
        for j, x in enumerate(batches(groups("source")["fit"], rng, 32)):
            source[j].append(m.features(x))
    return [torch.cat(v) for v in source]


def update(f, p, seed, init, mode, source_banks=None):
    u = mode in ("U", "replay")
    seq = p["u" if u else "copy"]
    n = len(seq)
    assert n == (2000 if u else 240)
    banks = replay(seed, init) if source_banks is None else source_banks
    rng = np.random.default_rng(90127)
    draws = np.stack([[rng.integers(len(bank), size=8) for bank in banks] for _ in seq])
    arrays = [seq, draws[:, 0], draws[:, 1]]
    if mode == "F":
        arrays += [p["positive"], p["negative"]]
        weights = torch.as_tensor(p["weights"], device="cuda", dtype=torch.float32)
    indices = [torch.as_tensor(a, device="cuda") for a in arrays]
    slot = [i[0].clone() for i in indices]
    w = torch.zeros(K, 5, device="cuda", requires_grad=True)
    m = torch.zeros_like(w)
    v = torch.zeros_like(w)
    t = np.arange(1, n + 1)
    sch = torch.tensor(
        np.stack(
            [
                0.003 * np.minimum(1, t / (n // 10)) / (1 - 0.9**t),
                np.sqrt(1 - 0.999**t),
            ],
            1,
        ),
        dtype=w.dtype,
        device=w.device,
    )
    rate = sch[0].clone()

    def step():
        ln, lq, d = likelihoods(f[slot[0]], w)
        target = (
            torch.logaddexp(ln + math.log1p(-EPS), lq + math.log(EPS))
            if mode == "U"
            else ln
        )
        loss = -(target / d).mean() + 0.01 * w.square().mean()
        for j, bank in enumerate(banks):
            ln, _, d = likelihoods(bank[slot[j + 1]], w)
            loss = loss - 0.5 * (ln / d).mean()
        if mode == "F":
            # Log posterior membership under the normalized mixture; retain original label weights.
            terms = []
            for label, ix in [(1, slot[3]), (-1, slot[4])]:
                ln, lq, d = likelihoods(f[ix], w)
                odds = lq - ln + math.log(EPS / (1 - EPS))
                terms.append(torch.nn.functional.softplus(-label * odds) / d)
            loss = loss + 0.5 * ((terms[0] + terms[1]) * weights).sum() / weights.sum()
        grad = torch.autograd.grad(loss, w)[0]
        with torch.no_grad():
            m.mul_(0.9).add_(grad, alpha=0.1)
            v.mul_(0.999).addcmul_(grad, grad, value=0.001)
            w.sub_(rate[0] * m / (v.sqrt() / rate[1] + 1e-8))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    with torch.no_grad():
        w.zero_()
        m.zero_()
        v.zero_()
    for t in range(n):
        for s, i in zip(slot, indices):
            s.copy_(i[t])
        rate.copy_(sch[t])
        graph.replay()
    assert torch.isfinite(w).all()
    return w.detach().clone()


def run(inp, arm, seed, init, backend=None):
    ident = json.loads((inp / "identity.json").read_text())
    if init == "random" and not ident["eligible"]:
        return
    net, sha = (parent if backend is None else backend.parent)(arm, seed, init)
    dst = (
        (OUT if backend is None else backend.OUT)
        / "banks"
        / inp.name
        / f"{arm}_{seed}_{init}"
    )
    receipt = dst / "receipt.json"
    if receipt.exists():
        j = json.loads(receipt.read_text())
        assert (
            j["parent"] == sha
            and j["bank"] == digest(dst / "scores.npz")
            and j["input"] == ident
        )
        return
    tic = time.monotonic()
    data = torch.from_numpy(np.load(inp / "numeric.npy")).cuda()
    ofs = torch.arange(-71, 1, device="cuda")

    def windows(ends):
        return data[
            torch.as_tensor(ends - ident["origin"], device="cuda")[:, None] + ofs
        ]

    modes = {}
    steps = {}
    if arm in ("full", "protected"):
        assert digest(inp / "plan.npz") == ident["plan"]
        plan = dict(np.load(inp / "plan.npz"))
        eligible = ident["eligible"]
        keys = (["u"] if init == "source" else []) + (
            ["copy", "positive", "negative"] if eligible else []
        )
        names = (
            (["U", "replay"] + (["F", "normal_support"] if eligible else []))
            if init == "source"
            else ["F"]
        )
        ends = np.unique(np.concatenate([plan[k].ravel() for k in keys]))
        with torch.no_grad():
            feat = torch.cat(
                [
                    net.features(windows(ends[i : i + 192]))
                    for i in range(0, len(ends), 192)
                ]
            )
        for k in keys:
            plan[k] = np.searchsorted(ends, plan[k])
        for name in names:
            modes[name] = update(
                feat,
                plan,
                seed,
                init,
                name,
                None if backend is None else backend.replay(seed, init),
            )
            steps[name] = len(plan["u" if name in ("U", "replay") else "copy"])
        del feat
    trained = time.monotonic()
    pp, qp = ident["panels"]["public"], ident["panels"]["query"]
    lo, hi = (
        qp
        if init == "random"
        else (min(pp[0], qp[0]), max(pp[1], qp[1]))
        if arm in ("full", "protected")
        else pp
    )
    arr = {}

    def add(name, s, a, b, panel):
        i, j = max(a, panel[0]), min(b, panel[1])
        if i < j:
            arr.setdefault(name, []).append(s[i - a : j - a].cpu().numpy())

    with torch.no_grad():
        for a in range(lo, hi, 192):
            b = min(a + 192, hi)
            x = windows(np.arange(a, b))
            law = net.law(x[:, :64].transpose(1, 2)) if backend is None else None
            f = net.features(x, law) if backend is None else net.features(x)
            if init == "source":
                sc = score(f)
                add("Z_public", sc, a, b, pp)
                if arm in ("full", "protected"):
                    add("Z_query", sc, a, b, qp)
                if arm == "protected":
                    for key, value in backend.controls(x, f).items():
                        add(key + "_public", value, a, b, pp)
                if arm == "full":
                    add("uniform_prior_public", score(f, fixed_prior=True), a, b, pp)
                    add(
                        "independent_marginals_public",
                        (f[:, 0, 22] - marginal_product(x, law)) / f[:, 0, 23],
                        a,
                        b,
                        pp,
                    )
            for key, w in modes.items():
                add(
                    ("random_" if init == "random" else "") + key + "_query",
                    score(f, w),
                    a,
                    b,
                    qp,
                )
    arrays = {k: np.concatenate(v) for k, v in arr.items()}
    for k, v in arrays.items():
        i, j = ident["panels"][k.rsplit("_", 1)[1]]
        assert len(v) == j - i and np.isfinite(v).all()
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "scores.npz", **arrays)
    write(
        receipt,
        dict(
            task=inp.name,
            variant=arm,
            init=init,
            seed=seed,
            parent=sha,
            input=ident,
            bank=digest(dst / "scores.npz"),
            seconds=time.monotonic() - tic,
            prepare_and_update_seconds=trained - tic,
            steps=steps,
            weights={k: w.tolist() for k, w in modes.items()},
        ),
    )
    print(inp.name, arm, seed, init, flush=True)


if __name__ == "__main__":
    shard, count = map(int, sys.argv[1:3])
    all_tasks = sorted((ROOT / "inputs").iterdir())
    for arm in ARMS:
        for seed in SEEDS:
            for task in all_tasks[shard::count]:
                run(task, arm, seed, "source")
                if arm in ("full", "protected"):
                    run(task, arm, seed, "random")
