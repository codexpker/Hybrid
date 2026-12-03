"""Same-version Z, robust/Gaussian U and event/normal/random-initialization F."""

from functools import lru_cache
import json
import time
import sys
import numpy as np
import torch
from .metric_shape import OUT, CANDIDATE, load, shape, quadratic, quantities, fit_path
from .relation_scale import parts, variance
from .receiver_score import stats, update, rank
from .anchored_cross import packed
from .revision_tail import groups
from .reference_score import pool, local
from .train import ROOT, batches, digest, write


def cache(details, y, a, v, ls):
    base, s, phi, d, limits, *_ = details
    # The decoder operates on standardized residuals. Precision comes only from Z.
    p = a * (s.square() / v[..., None])[..., None]
    r = (y - base) / s
    design = torch.stack([d, torch.ones_like(d)], -1)
    pd = p @ design
    q = quadratic(r, p)
    cross = (r.unsqueeze(-2) @ pd).squeeze(-2)
    gram = (design.mT @ pd).flatten(-2)
    return (
        torch.cat(
            [q[..., None], cross, gram, ls[..., None], d.mean(-1, True), limits, phi],
            -1,
        )
        .detach()
        .cpu()
        .numpy()
    )


def extract(w, m, cfg):
    (mu, p, v0, ls, z, ids), details = parts(m, w, decoder_cache=True)
    a, _ = shape(p)
    v = variance(z, v0, cfg["fits"][CANDIDATE])
    return cache(details, w[:, 64:].transpose(1, 2), a, v, ls)


def start(m):
    return m.mean_map.weight.detach().cpu().numpy().T.astype(float)


def verify(seed, init):
    m, cfg = load(seed, init)
    w = next(batches(groups("source")["select"], np.random.default_rng(831), 16))
    with torch.no_grad():
        (mu, p, v0, ls, z, ids), detail = parts(m, w, decoder_cache=True)
        a, vold = shape(p)
        ident1 = ((p - a / vold[..., None, None]).abs() / (1 + p.abs())).max().item()
        ident2 = (
            (torch.linalg.inv(a.double()).diagonal(dim1=-2, dim2=-1).mean(-1) - 1)
            .abs()
            .max()
            .item()
        )
        v = variance(z, v0, cfg["fits"][CANDIDATE])
        pz = (a / v[..., None, None]).double()
        base, s, phi, d, limits, *_ = [t.double() for t in detail]
        y = w[:, 64:].transpose(1, 2).double()
        f = cache((base, s, phi, d, limits), y, a.double(), v.double(), ls.double())
    ref = cfg["refs"][CANDIDATE]
    checks = []
    for shift in [0, 0.07]:
        W = torch.tensor(start(m) + shift, device=w.device, requires_grad=True)
        u, b = (2 * (phi @ W).tanh()).split(1, -1)
        center = u * d.mean(-1, True)
        forecast = base + s * (
            u * d - center + (center + b).clamp(limits[..., :1], limits[..., 1:])
        )
        q = quadratic(y - forecast, pz)
        div = torch.tensor(
            np.asarray(ref["scales"])[:, [0, 2]].sum(1)[
                np.searchsorted(ref["cuts"], f[..., 7], side="right")
            ],
            device=w.device,
        )
        loc = torch.log1p(q / 8) / div
        idx = loc.argsort(dim=-1, descending=True, stable=True)[
            :, : int(np.ceil(np.sqrt(w.shape[-1])))
        ]
        score = loc.gather(1, idx).mean(-1)
        der = torch.autograd.grad(score.sum(), W)[0].cpu().numpy()
        sc, g = rank(f, W.detach().cpu().numpy(), ref)
        dif = np.max(np.abs(sc - score.detach().cpu().numpy()))
        gd = np.max(np.abs(g.sum(0) - der))
        assert dif < 1e-6 and gd < 1e-5, (dif, gd)
        with torch.no_grad():
            ff = extract(w, m, cfg)
            physical_score = pool(local(stats(ff, W.detach().cpu().numpy()), ref))
            sf = float(np.max(np.abs(physical_score - sc)))
            _, stored_gradient = rank(ff, W.detach().cpu().numpy(), ref)
            storage_grad = float(np.max(np.abs(stored_gradient.sum(0) - der)))
            assert sf < 3e-3 and storage_grad < 3e-3, (sf, storage_grad)
        checks.append(
            dict(
                weight_shift=shift,
                score_error=dif,
                gradient_error=gd,
                storage_error=sf,
                storage_gradient_error=storage_grad,
            )
        )
    assert ident1 < 2e-6 and ident2 < 1e-4, (ident1, ident2)
    write(
        OUT / "checks" / f"{init}_{seed}.json",
        dict(
            parent=cfg["parent"],
            factorization=ident1,
            mean_inverse_trace=ident2,
            checks=checks,
        ),
    )


@lru_cache(6)
@torch.no_grad()
def replay(seed, init):
    m, cfg = load(seed, init)
    rng = np.random.default_rng(88013)
    banks = [[], []]
    for _ in range(8):
        for i, x in enumerate(batches(groups("source")["fit"], rng, 32)):
            banks[i].append(extract(x, m, cfg))
    return [np.concatenate(b) for b in banks]


@torch.no_grad()
def run(inp, seed, init):
    ident = json.loads((inp / "identity.json").read_text())
    if init == "random" and not ident["eligible"]:
        return
    path = OUT / "banks" / inp.name / f"{init}_{seed}"
    receipt = path / "receipt.json"
    parent_sha = digest(fit_path(seed, init))
    if receipt.exists():
        j = json.loads(receipt.read_text())
        assert (
            j["parent"] == parent_sha
            and j["input"] == ident
            and j["bank"] == digest(path / "scores.npz")
        )
        return
    tic = time.monotonic()
    m, cfg = load(seed, init)
    ref = cfg["refs"][CANDIDATE]
    w0 = start(m)
    x = torch.from_numpy(np.load(inp / "numeric.npy")).cuda()
    offsets = torch.arange(-71, 1, device=x.device)

    def windows(ends):
        return x[
            torch.as_tensor(ends - ident["origin"], device=x.device)[:, None] + offsets
        ]

    assert ident["plan"] == digest(inp / "plan.npz")
    plan = dict(np.load(inp / "plan.npz"))
    modes = (
        ["F"]
        if init == "random"
        else ["replay", "U"] + (["F", "normal_support"] if ident["eligible"] else [])
    )
    keys = (["u"] if init == "fresh" else []) + (
        ["copy", "positive", "negative"] if ident["eligible"] else []
    )
    ends = np.unique(np.concatenate([plan[k].ravel() for k in keys]))
    features = np.concatenate(
        [extract(windows(ends[a : a + 256]), m, cfg) for a in range(0, len(ends), 256)]
    )
    for k in keys:
        plan[k] = np.searchsorted(ends, plan[k])
    weights = {}
    steps = {}
    prep = time.monotonic()
    for mode in modes:
        steps[mode] = len(plan["u" if mode in ["replay", "U"] else "copy"])
        assert steps[mode] == (2000 if mode in ["replay", "U"] else 240)
        weights[mode] = update(features, plan, replay(seed, init), mode, w0, ref)
    trained = time.monotonic()
    del features
    pub, query = ident["panels"]["public"], ident["panels"]["query"]
    lo, hi = (
        (min(pub[0], query[0]), max(pub[1], query[1])) if init == "fresh" else query
    )
    scores = {}

    def add(name, span, a, b, values):
        left = max(a, span[0])
        right = min(b, span[1])
        if left < right:
            scores.setdefault(name, []).append(values[left - a : right - a])

    for a in range(lo, hi, 256):
        b = min(hi, a + 256)
        ws = windows(np.arange(a, b))
        ls, r, shape_a, vold, qs, vs, details, z = quantities(ws, m, cfg)
        if init == "fresh":
            for name, raw in qs.items():
                raw = packed(raw, ls)
                vals = pool(local(raw, cfg["refs"][name]))
                add(name + "_public", pub, a, b, vals)
                if name == CANDIDATE:
                    add("Z_query", query, a, b, vals)
                if name in ["I_center", "A_transfer"]:
                    add(
                        name + "_direct_public",
                        pub,
                        a,
                        b,
                        pool(local(raw, cfg["refs"]["I_keep"])),
                    )
        if a < query[1] and b > query[0]:
            ff = cache(details, ws[:, 64:].transpose(1, 2), shape_a, vs[CANDIDATE], ls)
            for mode, W in weights.items():
                vals = pool(local(stats(ff, W), ref))
                add(
                    ("random_" if init == "random" else "") + mode + "_query",
                    query,
                    a,
                    b,
                    vals,
                )
    banks = {k: np.concatenate(v) for k, v in scores.items()}
    for k, v in banks.items():
        a, b = ident["panels"][k.rsplit("_", 1)[1]]
        assert v.shape == (b - a,) and np.isfinite(v).all()
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "scores.npz", **banks)
    write(
        receipt,
        dict(
            task=inp.name,
            input=ident,
            variant=init,
            seed=seed,
            parent=parent_sha,
            bank=digest(path / "scores.npz"),
            weights={k: v.tolist() for k, v in weights.items()},
            displacements={
                k: float(np.linalg.norm(v - w0)) for k, v in weights.items()
            },
            steps=steps,
            prepare_seconds=prep - tic,
            update_seconds=trained - prep,
            seconds=time.monotonic() - tic,
        ),
    )
    print(inp.name, seed, init, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        for seed in (2025, 2026, 2027):
            for init in ("fresh", "random"):
                verify(seed, init)
    else:
        shard, total = map(int, sys.argv[1:3])
        jobs = [
            (p, s)
            for p in sorted((ROOT / "inputs").iterdir())
            for s in (2025, 2026, 2027)
        ]
        for p, seed in jobs[shard::total]:
            for init in ("fresh", "random"):
                run(p, seed, init)
