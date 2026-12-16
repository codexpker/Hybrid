"""One auxiliary objective. The model only sees the disturbed input."""

import sys
import json
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from ..visibility_generic.training import (
    block,
    identity,
    model,
    normal,
    tr,
    Cell,
    ARCHIVE,
    info,
    digest,
    write,
)
from ..visibility_generic.run import Entry
from ..time_visibility.score import last_patch, cache_last, last
from ..time_visibility.path import opened

ROOT = Path("results/lag_masked_conditional_denoising_v1")
PLAN = info(ARCHIVE / "conditional_denoising/plan.json")


def batch(b, idx):
    base, swapped, edited = b
    ix = np.arange(len(idx))
    changed = (base != edited).any(axis=2)
    assert changed.sum() == 2 * len(idx) and changed[ix, :, idx].all()
    u = base[ix, :, :, idx]
    assert np.array_equal(swapped[ix, :, :, idx], u[:, ::-1])
    np.testing.assert_allclose(
        np.linalg.norm(u - edited[ix, :, :, idx], axis=2),
        np.linalg.norm(u - u[:, ::-1], axis=2),
        rtol=2e-5,
        atol=1e-6,
    )
    clean, noisy = block(b).chunk(2)
    return (
        clean,
        noisy,
        torch.as_tensor(changed.reshape(len(clean), -1), device=noisy.device),
    )


def predict(m, x, h):
    return last_patch(m, x, h, cache_last(m, x))


def loss(y, x):
    return F.mse_loss(y, x.mT[..., -16:])


def probe(m, clean, z, h):
    def run(full):
        m.zero_grad(set_to_none=True)
        if full:
            result = opened(m, z, h)
            y = result["reconstruction"][:, :, -1]
            score = result["score"]
        else:
            y = predict(m, z, h)
            with torch.no_grad():
                score = last(m, z, h, cache_last(m, z))[0]
        mse = loss(y, clean)
        mse.backward()
        return y.detach(), mse.item(), tr.vectors(m, True), score.detach()

    x, a, g, s = run(True)
    y, b, k, t = run(False)
    torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(s, t, atol=2e-5, rtol=2e-5)
    rel = float((g - k).norm() / g.norm())
    assert rel < 1e-4 and np.isclose(a, b, rtol=2e-5, atol=2e-5)
    groups = {}
    for key, fn in [
        ("history", m.read.ar),
        ("encoder", m.encoder),
        ("head", m.head),
        ("key", m.read.key),
        ("value", m.read.value),
        ("readout", m.read.output),
    ]:
        groups[key] = float(
            torch.cat(
                [p.grad.flatten() for p in fn.parameters() if p.grad is not None]
            ).norm()
        )
        assert groups[key] > 0
    with torch.no_grad():
        changed = z.clone()
        changed[:, :, 0] += (
            torch.where(h[:, 0, -1:], h[:, 0], ~h[:, 0]).repeat_interleave(16, 1) * 7
        )
        hidden = float((predict(m, changed, h)[:, 0] - y[:, 0]).abs().max())
        target = clean.clone()
        target[:, -16:] += 1.0
        alt = loss(predict(m, z, h), target).item()
        assert hidden < 1e-6 and alt != b and torch.equal(y, predict(m, z, h))
        old = float((tr.forward(m, z, h)[0] - t).abs().max())
        assert old > 0
    return dict(
        pred=float((x - y).abs().max()),
        loss_error=abs(a - b),
        relative=rel,
        score_error=float((s - t).abs().max()),
        hidden=hidden,
        target_effect=alt - b,
        masked_difference=old,
        **groups,
    )


def auxiliary(m, items, step, weight, record, checks=None):
    rows = []
    for d, (clean, z, which) in enumerate(items):
        h = tr.evaluation_masks(z.size(-1), z.device)[step % 5].expand(len(z), -1, -1)
        if checks is not None:
            for edited, x in enumerate([clean, z]):
                checks.append(dict(domain=d, edited=edited, **probe(m, clean, x, h)))
            m.zero_grad(set_to_none=True)
            continue
        y = predict(m, z, h)
        value = loss(y, clean)
        (value * (weight / len(items))).backward()
        if record:
            with torch.no_grad():
                err = (y - clean.mT[..., -16:]).square().mean(-1)
                rows.append(
                    dict(
                        domain=d,
                        all=value.item(),
                        edited=err[which].mean().item(),
                        peer=err[~which].mean().item(),
                        share=(err[which].sum() / err.sum()).item(),
                    )
                )
    return rows


def inputs(c):
    streams = tr.pools(c.kind, 2)
    ids = [
        np.load(tr.ROOT / c.kind / f"fit{i}.npz")["info"][:, 3].astype(int)
        for i in range(len(streams))
    ]
    for step, blocks in enumerate(zip(*streams)):
        yield (
            blocks,
            [
                batch(b, j[2 * step : 2 * step + 2])
                for b, j in zip(blocks, ids, strict=True)
            ],
        )


def calibrate(c, src, first):
    m = model(c, True)
    probes, checks = [], []
    for step, (_, items) in enumerate(inputs(c)):
        if not step:
            auxiliary(m, items, step, 1.0, True, checks)
        m.zero_grad(set_to_none=True)
        row = normal.ordinary(m, src, step, c.seed)
        g = tr.vectors(m, True)
        if not step:
            for k, v in {**row, "grad": float(g.norm())}.items():
                np.testing.assert_allclose(v, first[k], rtol=1e-5, atol=1e-6)
        m.zero_grad(set_to_none=True)
        auxiliary(m, items, step, 1.0, False)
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
    return dict(weight=weight, probes=probes, checks=checks, first=first)


def run(kind, seed):
    arm = "O-DN"
    ref = next(
        z for z in PLAN["parents"] if z["kind"] == kind and int(z["seed"]) == seed
    )
    assert digest(Entry(seed, "O-G", kind).endpoint) == ref["generic"]
    c = Cell(kind, seed, "Normal")
    dest = ROOT / "train" / kind / str(seed) / arm
    meta, first = identity(c, True)
    assert (
        meta["reference"] == ref["opened"]
        and meta["parent"] == ref["sha256"]
        and meta["plan"] == ref["plan"]
    )
    src = normal.source(c)
    start = monotonic()
    config = calibrate(c, src, first)
    dest.mkdir(exist_ok=False, parents=True)
    config["seconds"] = monotonic() - start
    write(dest / "fixed.json", config)
    print(kind, seed, arm, config["weight"], flush=True)
    m = model(c, True)
    opt = tr.optimizer(m)
    assert not opt.state
    it = inputs(c)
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
            blocks, items = next(it)
            for b in blocks:
                for j in (0, 2):
                    fingerprint.update(b[j].tobytes())
            aux = auxiliary(m, items, step, config["weight"], record)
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
    assert fingerprint.hexdigest() == ref["stream"]
    meta.update(
        generic=ref["generic"],
        kind=kind,
        seed=seed,
        condition=arm,
        objective="DN",
        peer_information="complete",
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
    run(sys.argv[1], int(sys.argv[2]))
