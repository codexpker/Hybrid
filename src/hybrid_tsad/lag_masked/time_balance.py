"""Matched Time-G target influence and source replay. No target labels."""

import sys
import time
import json
from pathlib import Path
import torch
import numpy as np
from . import time_adapt as ref, correspondence_train as tr
from .projection_rng import preserve_normal_dropout_rng
from .model import mask_pair, evaluation_masks
from .data import Source, digest, write
from .innovation_train import load as load

ROOT = Path("results/lag_masked_time_balance_v1")
SEEDS = ref.SEEDS
DOMAINS = ref.DOMAINS
ARMS = ("U1", "U2", "U3")
JOBS = [(d, s, k) for s in SEEDS for k in ("U3", "U1", "U2") for d in ("SMD", "PSM")]
read = ref.read


def folder(d, s, k):
    return ROOT / d / str(s) / k


def checkpoint(d, s, k):
    return (
        folder(d, s, k) / "final.pt"
        if k in ARMS
        else ref.ck(d, s, "U" if k == "U0" else k)
    )


def fields(m, x, mask):
    o = m(x, mask, loss=False)
    t = x.mT.unflatten(-1, (12, 16))
    r = o["reconstruction"]
    emb = m.encoder.patch_embedding
    sim = emb(r) @ emb(t).mT / 0.1
    patch = -sim.log_softmax(-2).diagonal(dim1=-2, dim2=-1).mean(-1)
    ar = sum((v["past"] - t).square().mean((-1, -2)) for v in o["views"]) * 0.5
    return (r - t).square().mean((-1, -2)) + 0.005 * patch + ar


def masks(m, x):
    out = []
    for i, b in enumerate(x.split(4)):
        h = mask_pair(len(b), b.shape[-1], device=x.device)
        out.append(h)
        if i + 1 < len(x) // 4:
            preserve_normal_dropout_rng(m, b, h)
    return torch.cat(out)


def source(src, plan, d, i):
    return torch.as_tensor(
        src.windows(d, plan[f"id{d}"][i], plan[f"end{d}"][i]), device="cuda"
    )


def pairs(pool):
    return [
        (torch.as_tensor(y[0], device="cuda"), torch.as_tensor(y[2], device="cuda"))
        for y in (next(x) for x in pool)
    ]


def gradient(m, y, keep=False):
    gs = torch.autograd.grad(
        y, list(m.parameters()), allow_unused=True, retain_graph=keep
    )
    return torch.cat([g.flatten() for g in gs if g is not None]), [
        p for p, g in zip(m.parameters(), gs) if g is not None
    ]


def terms(m, x, h, a):
    v = fields(m, x, h)
    w = (a / v.detach().clamp_min(1e-12)).clamp_max(1.0)
    return v, w


def calibrate(seed):
    m, parent = ref.init(seed)
    cfg = read(ref.old(seed) / "real/fixed.json")
    src = Source()
    plan, sha = src.schedule(seed, "adapt", 2000, 8)
    aux = tr.pools("real", 2)
    losses = []
    ratios = []
    samples = []
    for i in range(8):
        both = []
        for d in (0, 1):
            x = source(src, plan, d, i)
            torch.manual_seed(seed * 1000000 + i * 10 + d + 1)
            h = masks(m, x)
            v = fields(m, x, h)
            native = m(x, h)["loss"]
            g, params = gradient(m, v.mean())
            g0, _ = gradient(m, native)
            assert (g - g0).norm() < 2e-5 * g0.norm()
            torch.testing.assert_close(v.mean(), native)
            both.append(g)
            losses.extend(v.detach().cpu().numpy())
            samples.append((x, h))
        m.zero_grad(set_to_none=True)
        tr.aux_grad(m, pairs(aux), i % 5, cfg["scale"], cfg["weight"]["Generic"])
        normal = (both[0] + both[1]) * 0.5
        full = normal + torch.cat(
            [
                (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                for p in params
            ]
        )
        ratios.append(float(normal.norm() / full.norm().clamp_min(1e-10)))
    a = float(np.median([np.quantile(v, 0.95) for v in losses]))
    norms = []
    for x, h in samples:
        for xx, hh in zip(x.split(1), h.split(1)):
            v, w = terms(m, xx, hh, a)
            norms.append(gradient(m, (v * w).mean())[0].norm().item())
    out = dict(
        seed=seed,
        parent=parent,
        plan=sha,
        cap=a,
        bound=float(np.quantile(norms, 0.9)),
        source=1 + float(np.median(ratios)),
        ratios=ratios,
        gradients=norms,
    )
    assert all(np.isfinite(norms)) and min(norms) > 0
    write(ROOT / f"fit{seed}.json", out)
    print(seed, a, out["bound"], out["source"], flush=True)


class Graph:
    def __init__(self, fn, *inputs):
        self.inputs = [x.clone() for x in inputs]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.out = fn(*self.inputs)

    def __call__(self, *args):
        for x, y in zip(self.inputs, args):
            x.copy_(y)
        self.g.replay()
        return tuple(z.clone() for z in self.out)


def gradloss(m, x, h, mode, fit):
    if mode:
        v, w = terms(m, x, h, fit["cap"])
        g, _ = gradient(m, (v * w).mean())
        n = g.norm()
        b = (fit["bound"] / n.clamp_min(1e-12)).clamp_max(1.0)
        return g * b, torch.stack([v.mean(), n, b, w.mean()])
    v = m(x, h)["loss"]
    return gradient(m, v)[0], v.detach()


def proxy(m, x, h, a):
    s = tr.forward(m, x, h)[0]
    u, v = s.chunk(2)
    y = torch.nn.functional.softplus(1 + (u[:, None] - v[None, :]) / a).mean()
    return gradient(m, y)[0], y.detach()


def run(d, s, k, test=False, *, selective=None):
    root, dest, weights = (
        selective if selective is not None else (ROOT, folder(d, s, k), None)
    )
    if weights is not None:
        assert k == "U4" and weights.shape == (2000, 16) and not weights.requires_grad

    def weighted(b, mask, w):
        v = fields(m, b, mask).mean(1)
        return gradient(m, (v * w).mean())[0], torch.stack(
            [v.mean(), (v * w).mean()]
        ).detach()

    m, sha = ref.init(s)
    fit = read(root / f"fit{s}.json")
    cfg = read(ref.old(s) / "real/fixed.json")
    src = Source()
    plan, ph = src.schedule(s, "adapt", 2000, 8)
    pool = ref.Pool(d)
    base = read(ref.paths(d, s) / "verified.json")
    assert (
        base["target"] == pool.identity["plan"]
        and base["parent"] == fit["parent"] == sha
        and base["plan"] == ph == fit["plan"]
    )
    if not test:
        dest.mkdir(parents=True, exist_ok=True)
        assert not (dest / "curve.jsonl").exists()
    opt = tr.optimizer(m)
    assert not opt.state
    aux = tr.pools("real", 2)
    bound = k in ("U1", "U3")
    scale = fit["source"] if k in ("U2", "U3") else 1.0
    cache = {}

    def graph(key, fn, x, h, *extra):
        if key not in cache:
            cache[key] = Graph(fn, x, h, *extra)
        return cache[key](x, h, *extra)

    start = time.monotonic()
    for i in range(12 if test else 2000):
        torch.manual_seed(s * 1000000 + 10 * i)
        x = pool.get(pool.plan["u"][i])
        h = masks(m, x)
        n = 1 if bound else 4
        if not i:
            gg, params = gradient(m, m(x[:4], h[:4])["loss"])
            count = sum(p.numel() for p in params)
            sizes = [p.numel() for p in params]
            assert count == len(gg)
        if weights is None:
            gt, stats = zip(
                *(
                    graph(
                        "target",
                        lambda b, mask: gradloss(m, b, mask, bound, fit),
                        xx,
                        hh,
                    )
                    for xx, hh in zip(x.split(n), h.split(n))
                )
            )
        else:
            gt, stats = zip(
                *(
                    graph("target", weighted, xx, hh, w)
                    for xx, hh, w in zip(x.split(n), h.split(n), weights[i].split(n))
                )
            )
            if i == 0:
                ones = torch.ones_like(weights[i])
                unweighted = torch.stack(
                    [
                        graph("target", weighted, xx, hh, w)[0]
                        for xx, hh, w in zip(x.split(n), h.split(n), ones.split(n))
                    ]
                ).mean(0)
                # Independent per-window native losses include all three terms.
                check = torch.stack(
                    [
                        gradient(m, m(xx, hh)["loss"])[0] * w
                        for xx, hh, w in zip(x.split(1), h.split(1), weights[i])
                    ]
                ).mean(0)
                assert (
                    torch.stack(gt).mean(0) - check
                ).norm() < 2e-4 * check.norm() + 1e-6
        gt = torch.stack(gt).mean(0)
        stats = torch.stack(stats)
        targets = stats.mean(0).reshape(-1)
        row = {}
        source_grads = []
        for j in (0, 1):
            torch.manual_seed(s * 1000000 + i * 10 + j + 1)
            x = source(src, plan, j, i)
            h = masks(m, x)
            gs, ls = zip(
                *(
                    graph(j, lambda b, mask: gradloss(m, b, mask, False, fit), xx, hh)
                    for xx, hh in zip(x.split(4), h.split(4))
                )
            )
            source_grads.append(torch.stack(gs).mean(0))
            row[f"source{j}"] = torch.stack(ls).mean()
        aux_grads = []
        for j, (x, y) in enumerate(pairs(aux)):
            z = torch.cat([x.flatten(0, 1), y.flatten(0, 1)])
            if i == 0:
                cache[f"mask{j}"] = evaluation_masks(z.size(-1), "cuda")
            h = cache[f"mask{j}"][i % 5].expand(len(z), -1, -1)
            g, loss = graph(
                j + 2, lambda b, mask: proxy(m, b, mask, cfg["scale"][j]), z, h
            )
            aux_grads.append(g)
            row[f"aux{j}"] = loss
        gs = 0.5 * (sum(source_grads) + base["weight"] * sum(aux_grads))
        g = gt + scale * gs
        assert len(g) == count
        if i == 0:
            m.zero_grad(set_to_none=True)
            raw = tr.native(m, (src, plan), pool, 0, s)
            a = tr.aux_grad(
                m, pairs(tr.pools("real", 2)), 0, cfg["scale"], base["weight"]
            )
            orig = torch.cat([p.grad.flatten() for p in params])
            if not bound:
                verify = gt if weights is None else unweighted
                frac = float((verify + gs - orig).norm() / orig.norm())
                print("native relative gradient error", frac, flush=True)
                assert frac < 1e-4
            np.testing.assert_allclose(raw["target"], float(targets[0]), rtol=1e-5)
            for j in (0, 1):
                np.testing.assert_allclose(
                    [raw[f"source{j}"], a[j][0]],
                    [float(row[f"source{j}"]), float(row[f"aux{j}"])],
                    rtol=2e-5,
                )
            if bound:
                assert stats[:, 1].mul(stats[:, 2]).max() <= fit["bound"] * 1.0001
        opt.zero_grad(set_to_none=True)
        for p, v in zip(params, g.split(sizes)):
            p.grad = v.view_as(p)
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if not test and i + 1 in (100, 1000, 1995):
            tr.E.save(dest / f"step{i + 1}.pt", m, opt, i + 1, parent=sha)
        if i == 0 or (i + 1) % 100 == 0 or test:
            row = {a: float(b) for a, b in row.items()}
            row.update(
                step=i + 1,
                target=float(targets[0]),
                gt=float(gt.norm()),
                gs=float(gs.norm()),
                cos=float(torch.cosine_similarity(gt, gs, 0)),
                grad=float(norm),
                seconds=time.monotonic() - start,
            )
            if weights is not None:
                row.update(
                    weighted=float(targets[1]), mean_weight=float(weights[i].mean())
                )
            if bound:
                row.update(
                    uncapped=float(targets[1]),
                    window_weight=float(targets[2]),
                    channel_weight=float(targets[3]),
                )
            if not test:
                with open(dest / "curve.jsonl", "a") as f:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
            print(d, s, k, row, flush=True)
    if test:
        return
    meta = dict(
        seed=s,
        domain=d,
        stage=k,
        steps=2000,
        source=scale,
        balance=bound,
        fit=digest(root / f"fit{s}.json"),
        **({"adapt_sha": digest(dest / "adapt.npz")} if weights is not None else {}),
        **{
            b: base[b]
            for b in ("parent", "config", "weight", "scale", "pairs", "target", "plan")
        },
    )
    tr.E.save(dest / "final.pt", m, opt, 2000, **meta)
    write(
        dest / "done.json",
        dict(
            **meta,
            checkpoint=digest(dest / "final.pt"),
            seconds=time.monotonic() - start,
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "fit":
        calibrate(int(sys.argv[2]))
    else:
        run(*JOBS[int(sys.argv[1])], test="test" in sys.argv)
