"""Replay the frozen old FIT stream once. Separate projected heads and convex weak terms."""

from collections import defaultdict
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from ..tf_multiscale.readout import Replay, loss as old_loss
from ..tf_balance.sampling import batches
from ..lag_masked.data import Source
from ..conditional_response.campaign import wait
from .model import Model, STATES
from .common import register, check, verify_v3, V3, CFG, folder, read, write
from .scores import combine, spec, paths, weak


def loss(s, q, y, v):
    loc = F.binary_cross_entropy_with_logits(
        q, y[..., None].expand_as(q), reduction="none"
    ).mean(-1)
    result = F.binary_cross_entropy_with_logits(s, y.amax(1))
    for k in (0, 1):
        flag = v & (y == k)
        result = result + 0.5 * ((loc * flag).sum() / flag.sum().clamp_min(1))
    return result


def fit(name, data, bias):
    start = time.monotonic()
    path, pool, kind = spec(name)
    w = torch.tensor([1.0, 0.0, 0.0, 0.0], device=bias.device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=CFG["fit_lr"])
    audit = []
    for i, (z, y, v, _) in enumerate(data):
        opt.zero_grad(set_to_none=True)
        s, q, _ = combine(z[path], w, bias, pool, kind)
        objective = loss(s, q, y, v)
        if not pool and i in (0, 599, 1199):
            old = old_loss(q, bias, y, v)
            assert torch.equal(old, objective)
            assert torch.equal(
                torch.autograd.grad(old, w, retain_graph=True)[0],
                torch.autograd.grad(objective, w, retain_graph=True)[0],
            )
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_([w], 1, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            w[0].clamp_(min=0)
            w[2:].clamp_(min=0)
        if i + 1 in (1, 600, 1200):
            audit.append(
                dict(
                    step=i + 1,
                    loss=objective.item(),
                    gradient=norm.item(),
                    w=w.tolist(),
                )
            )
    assert i + 1 == CFG["fit_steps"]
    return w.tolist(), dict(seconds=time.monotonic() - start, trace=audit)


@torch.no_grad()
def cache(seed):
    start = time.monotonic()
    net = Model(seed, STATES)

    def forward(x):
        z, _, ref, _ = net(x, detail=True)
        return torch.cat(
            [z.permute(1, 0, 2, 3, 4).flatten(1), torch.stack(weak(ref), 1)], 1
        )

    data = []
    audit = {}
    missing = defaultdict(list)
    pairs = []
    refs = {}
    graphs = {}
    for i, b, _, _, _ in batches(Source().groups["fit"], audit):
        x = b.x.cuda()
        c = x.size(1)
        if c not in graphs:
            graphs[c] = Replay(forward, x)

        def unpack(v):
            return paths(v[:, :-2].reshape(8, len(STATES), c, 4, 3).transpose(0, 1)), v[
                :, -2:
            ]

        out = graphs[c](x)
        z, w = unpack(out)
        data.append((z, b.local_label[..., -1].cuda(), b.observed[..., -1].cuda(), w))
        for j, m in enumerate(b.edit_metadata):
            if m["kind"] != "weak":
                continue
            pos = 8 * i + j
            pairs.append((pos, m["domain"], int(np.sign(m["amplitude"]))))
            normal = b.normal_reference[j]
            same = [r for r, t in enumerate(b.x) if torch.equal(t, normal)]
            if same:
                r = same[0]
                assert not b.local_label[r].any()
                refs[pos] = (z["back32"][r], w[r])
            else:
                missing[c].append((pos, normal.clone()))
        if (i + 1) % 300 == 0:
            print(seed, "cached", i + 1)
    assert audit["hashes"]["R"] == CFG["old"] and len(pairs) == 1000
    hits = len(refs)
    for c, rows in missing.items():
        for i in range(0, len(rows), 8):
            part = rows[i : i + 8]
            x = torch.stack([t for _, t in part]).cuda()
            x = torch.cat([x, x[:1].expand(8 - len(x), -1, -1)])
            z, w = unpack(graphs[c](x))
            for r, (pos, _) in enumerate(part):
                refs[pos] = (z["back32"][r], w[r])
    assert len(refs) == 1000
    torch.cuda.synchronize()
    return (
        data,
        refs,
        pairs,
        net.tf.bias,
        dict(
            seconds=time.monotonic() - start,
            hits=hits,
            additional=1000 - hits,
            stream=audit["hashes"]["R"],
        ),
    )


def solve(s, y, w, groups):
    def evaluate(g):
        x = torch.tensor(g, dtype=torch.float64, requires_grad=True)
        general = F.binary_cross_entropy_with_logits(s + x * w, y)
        pair = torch.stack([F.softplus(a + x * b).mean() for a, b in groups]).mean()
        total = 0.5 * (general + pair) + 0.0005 * x.square()
        total.backward()
        return dict(
            gamma=g,
            derivative=x.grad.item(),
            general=general.item(),
            weak=pair.item(),
            total=total.item(),
        )

    before = evaluate(0.0)
    lo = hi = 0.0
    if before["derivative"] < 0:
        hi = 1.0
        while evaluate(hi)["derivative"] < 0:
            hi *= 2
        while hi - lo >= 1e-7:
            mid = (lo + hi) / 2
            if evaluate(mid)["derivative"] < 0:
                lo = mid
            else:
                hi = mid
    return dict(before=before, after=evaluate((lo + hi) / 2), width=hi - lo)


def calibrate(w, data, bias, pairs, refs):
    def pool(x):
        return combine(x, w, bias, True)[0]

    s = torch.cat([pool(z["back32"]) for z, *_ in data]).double().cpu()
    y = torch.cat([v.amax(1) for _, v, *_ in data]).double().cpu()
    weak_values = torch.cat([v for *_, v in data]).double().cpu()
    groups = defaultdict(list)
    for pos, d, sign in pairs:
        groups[f"{d}_{sign}"].append(pos)
    assert sorted(map(len, groups.values())) == [100, 100, 200, 200, 200, 200]
    normals = {}
    for k, idx in groups.items():
        v, t = zip(*[refs[i] for i in idx])
        normals[k] = pool(torch.stack(v)).double().cpu(), torch.stack(t).double().cpu()
    results = {}
    for j, name in enumerate(("B3", "B2-end")):
        parts = []
        for k, idx in groups.items():
            normal, u = normals[k]
            parts.append(
                (normal[:, None] - s[idx], u[:, j, None] - weak_values[idx, j])
            )
        results[name] = solve(s, y, weak_values[:, j], parts)
    return results, {k: len(v) for k, v in groups.items()}


def run(seed):
    root = folder(seed)
    if seed == 2025:
        verify_v3()
        if not (root / "registration.json").exists():
            register(seed)
    else:
        for k in ("AR16", "AR-MS", "A-MS"):
            wait(root / k / "final.json")
            meta = read(root / k / "final.json")
            assert meta["config"] == check(seed) and meta["complete"] == 32000
        assert (
            read(root / "AR16/final.json")["init"]
            == read(root / "AR-MS/final.json")["init"]
        )
    assert not (root / "heads.json").exists()
    start = time.monotonic()
    data, refs, pairs, bias, cache_meta = cache(seed)
    weights = {}
    if seed == 2025:
        frozen = read(V3 / "frozen.json")["coeff"]
        weights = {k: frozen["AR-MS.ResMS" if k == "A0" else k] for k in CFG["fit"][3:]}
    traces = {}
    for name in CFG["fit"]:
        if name not in weights:
            weights[name], traces[name] = fit(name, data, bias)
            print(name, weights[name])
    t = time.monotonic()
    weak_results, counts = calibrate(
        torch.tensor(weights["B2"], device="cuda"), data, bias, pairs, refs
    )
    gamma = {k: v["after"]["gamma"] for k, v in weak_results.items()}
    print(seed, gamma, counts)
    write(
        root / "heads.json",
        dict(
            weights=weights,
            trace=traces,
            cache=cache_meta,
            counts=counts,
            weak=weak_results,
            gamma=gamma,
            bias=bias.item(),
            weak_seconds=time.monotonic() - t,
            registration=check(seed),
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]))
