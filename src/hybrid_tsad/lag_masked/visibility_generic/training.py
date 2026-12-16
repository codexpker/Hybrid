"""Normal replay and registered Generic on exactly the same information path."""

import sys
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
import torch
from torch.nn import functional as F
import numpy as np
from ..balanced_interaction import train as normal
from ..balanced_interaction.design import Cell, ARCHIVE, info, digest
from ..time_visibility.train import FullPeers
from ..time_visibility.freeze import ROOT as TV
from ..time_visibility.score import cache_last, last
from .. import correspondence_train as tr
from ..data import write

ROOT = Path("results/lag_masked_visibility_generic_v1")
PLAN = info(ARCHIVE / "visibility_generic/plan.json")


def deploy_group(m, z, h, opened, fast=True):
    if not fast:
        return m(z, h, loss=False)["score"]
    if opened:
        return last(m, z, h, cache_last(m, z))[0]
    return tr.forward(m, z, h)[0]


def pair_loss(s, scale):
    clean, proxy = s.chunk(2)
    assert clean.shape == (4,)
    return F.softplus(1 + (clean[:, None] - proxy[None, :]) / scale).mean(), (
        proxy - clean
    ).mean()


def probe(m, z, h, a, opened):
    def calc(fast):
        m.zero_grad(set_to_none=True)
        y = deploy_group(m, z, h, opened, fast)
        loss = pair_loss(y, a)[0]
        loss.backward()
        return y.detach(), tr.vectors(m, True), loss.item()

    x, g, u = calc(False)
    y, k, v = calc(True)
    tr.validate(y, x)
    rel = ((g - k).norm() / g.norm()).item()
    assert rel < 1e-4 and abs(u - v) < 2e-5 and g.norm() > 0
    with torch.no_grad():
        old = tr.forward(m, z, h)[0]
        diff = float((y - old).abs().max())
        assert diff > 0 if opened else diff == 0
    return dict(
        clean_error=float(abs(x[:4] - y[:4]).max()),
        proxy_error=float(abs(x[4:] - y[4:]).max()),
        loss_error=abs(u - v),
        relative=rel,
        complete_grad=float(g.norm()),
        vs_old=diff,
    )


def block(b):
    return torch.cat(
        [torch.as_tensor(b[i], device="cuda").flatten(0, 1) for i in (0, 2)]
    )


def auxiliary(m, items, step, scales, weight, opened):
    assert isinstance(m, FullPeers) == opened and not m.training
    result = []
    for z, a in zip(items, scales, strict=True):
        h = tr.evaluation_masks(z.size(-1), z.device)[step % 5].expand(len(z), -1, -1)
        value, gap = pair_loss(deploy_group(m, z, h, opened), a)
        (value * (weight / len(items))).backward()
        result.append([value.item(), gap.item()])
    return result


def identity(c, opened):
    p = next(
        row
        for row in PLAN["parents"]
        if row["kind"] == c.kind and int(row["seed"]) == c.seed
    )
    assert all(p[k] == v for k, v in c.parent.items())
    d = TV / "train" / c.kind / str(c.seed) if opened else c.work
    r = info(d / "done.json")
    key = p["opened" if opened else "masked"]
    assert r["parent"] == p["sha256"] == digest(p["path"]) and r["plan"] == p["plan"]
    assert r["checkpoint"] == key == digest(d / "final.pt") and r["steps"] == 2000
    ck = torch.load(d / "final.pt", weights_only=True, map_location="cpu")
    assert (
        ck["model_type"] == "innovation_C"
        and ck["seed"] == c.seed
        and ck["step"] == 2000
    )
    assert (
        ck["parent"] == p["sha256"]
        and (ck.get("peer_information") == "complete") == opened
    )
    assert ck["plan"] == p["plan"] and ck["objective"] == "Normal"
    pairs = [digest(tr.ROOT / c.kind / f"fit{i}.npz") for i in range(len(c.sources))]
    assert pairs == PLAN["fit"][c.kind]
    return dict(
        parent=p["sha256"],
        plan=p["plan"],
        reference=key,
        pairs=pairs,
        normal_seconds=r["seconds"],
    ), json.loads((d / "curve.jsonl").read_text().splitlines()[0])


def model(c, opened):
    m = normal.initial(c)
    if opened:
        m.__class__ = FullPeers
    return m


def calibrate(c, src, opened, first):
    m = model(c, opened)
    scales = []
    for it in tr.pools(c.kind, 64):
        z = torch.as_tensor(next(it)[0], device="cuda").flatten(0, 1)
        assert len(z) == 128
        with torch.no_grad():
            scales.append(
                max(1e-6, torch.cat([m.score(v) for v in z.split(16)]).std().item())
            )
    checks = []
    probes = []
    for step, blocks in enumerate(zip(*tr.pools(c.kind, 2))):
        items = [block(b) for b in blocks]
        if not step:
            for z, a in zip(items, scales):
                h = tr.evaluation_masks(z.size(-1), z.device)[0].expand(len(z), -1, -1)
                checks.append(probe(m, z, h, a, opened))
        m.zero_grad(set_to_none=True)
        row = normal.ordinary(m, src, step, c.seed)
        g = tr.vectors(m, True)
        if not step:
            for k, v in {**row, "grad": float(g.norm())}.items():
                np.testing.assert_allclose(v, first[k], rtol=1e-5, atol=1e-6)
        m.zero_grad(set_to_none=True)
        auxiliary(m, items, step, scales, 1.0, opened)
        q = tr.vectors(m, True)
        probes.append(
            dict(
                step=step,
                normal=float(g.norm()),
                unit=float(q.norm()),
                ratio=float(g.norm() / (q.norm() + 1e-12)),
                cos=float(F.cosine_similarity(g, q, dim=0)),
            )
        )
        if step == 7:
            break
    weight = float(np.median([v["ratio"] for v in probes]))
    assert len(probes) == 8 and np.isfinite(weight) and weight > 0
    return dict(scale=scales, weight=weight, checks=checks, probes=probes, first=first)


def run(kind, seed, arm):
    assert arm in ("M-G", "O-G")
    opened = arm == "O-G"
    c = Cell(kind, seed, "Normal")
    dest = ROOT / "train" / kind / str(seed) / arm
    meta, first = identity(c, opened)
    src = normal.source(c)
    start = monotonic()
    config = calibrate(c, src, opened, first)
    dest.mkdir(exist_ok=False, parents=True)
    config["seconds"] = monotonic() - start
    write(dest / "fixed.json", config)
    print(kind, seed, arm, config["scale"], config["weight"], flush=True)
    m = model(c, opened)
    opt = tr.optimizer(m)
    assert not opt.state
    it = tr.pools(kind, 2)
    fingerprint = sha256()
    norms = []
    start = monotonic()
    with (dest / "curve.jsonl").open("x") as log:
        for step in range(2000):
            opt.zero_grad(set_to_none=True)
            row = normal.ordinary(m, src, step, seed)
            record = step == 0 or (step + 1) % 100 == 0
            if record:
                g = tr.vectors(m, True)
            blocks = [next(stream) for stream in it]
            for b in blocks:
                for j in (0, 2):
                    fingerprint.update(b[j].tobytes())
            aux = auxiliary(
                m,
                [block(b) for b in blocks],
                step,
                config["scale"],
                config["weight"],
                opened,
            )
            if record:
                q = tr.vectors(m, True) - g
                if step == 0:
                    for k, v in row.items():
                        np.testing.assert_allclose(v, first[k], rtol=1e-5, atol=1e-6)
                row.update(
                    normal_grad=float(g.norm()),
                    aux_grad=float(q.norm()),
                    relative=float(q.norm() / g.norm()),
                    cos=float(F.cosine_similarity(g, q, dim=0)),
                )
            grad = float(
                torch.nn.utils.clip_grad_norm_(
                    m.parameters(), 1.0, error_if_nonfinite=True
                )
            )
            opt.step()
            norms.append(grad)
            if record:
                row.update(
                    step=step + 1, grad=grad, aux=aux, seconds=monotonic() - start
                )
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(step + 1, grad, row["relative"], row["seconds"], flush=True)
    meta.update(
        kind=kind,
        seed=seed,
        condition=arm,
        objective="Generic",
        peer_information="complete" if opened else "masked",
        scale=config["scale"],
        weight=config["weight"],
        stream=fingerprint.hexdigest(),
        config=digest(dest / "fixed.json"),
    )
    end = dest / "final.pt"
    tr.E.save(end, m, opt, 2000, **meta)
    write(
        dest / "done.json",
        dict(
            **meta,
            steps=2000,
            checkpoint=digest(end),
            path=end.as_posix(),
            curve=digest(log.name),
            seconds=monotonic() - start,
            peak=torch.cuda.max_memory_allocated(),
            clipped=int((np.array(norms) > 1).sum()),
            median=float(np.median(norms)),
            p95=float(np.quantile(norms, 0.95)),
            code=tr.E.CODE_SHA,
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3])
