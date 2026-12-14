"""Independent predictor checks and normal risk decompositions. No event annotations."""

import sys
import time
import numpy as np
import pandas as pd
import torch
from .innovation_train import OUT, Run, load, old
from .data import Source, Target, gather, tasks, digest, write
from .model import evaluation_masks
from .guided_model import statistics, best, driver


def check(m, x):
    m.eval()
    mask = evaluation_masks(x.shape[-1], "cuda")[0].expand(len(x), -1, -1)
    y = x + mask.repeat_interleave(16, -1).mT * 7
    with torch.no_grad():
        a, u = m.view(x, mask, True)
        b, v = m.view(y, mask, True)
        for k in ["alpha", "legal", "attention", "own", "past", "delta"]:
            assert torch.equal(u[k], v[k]), k
        assert torch.equal(a, b)
        yy = x.clone()
        yy[:, 80:] += 3
        z = m.view(yy, mask, True)[1]
        assert torch.equal(
            z["past"].flatten(-2)[..., :81], u["past"].flatten(-2)[..., :81]
        )
        ids = torch.arange(x.size(-1), device=x.device)
        assert not u["legal"][
            ..., (ids[:, None] == ids.repeat_interleave(7)[None, :])
        ].any()
        yy = x.clone()
        yy[:, :, 1:] += 1
        pred, z = m.view(yy, mask, True)
        assert torch.equal(u["own"][:, 0], z["own"][:, 0])
        delta = (a[:, 0] - pred[:, 0]).abs().mean()
    o = m(x, mask)
    pars = list(m.named_parameters())
    result = dict(
        parameters=sum(p.numel() for _, p in pars),
        peer_effect=float(delta),
        hidden_maxdiff=float((a - b).abs().max()),
    )
    for name in ("native", "history", "loss"):
        grads = torch.autograd.grad(
            o[name], [p for k, p in pars], retain_graph=True, allow_unused=True
        )
        for group in [
            "read.ar",
            "read.order",
            "read.guide",
            "read.value",
            "head",
            "encoder",
        ]:
            result[name + "_" + group] = (
                sum(
                    float(g.square().sum())
                    for (k, p), g in zip(pars, grads)
                    if k.startswith(group) and g is not None
                )
                ** 0.5
            )
    assert result["history_read.ar"] > 0 and result["native_read.ar"] > 0
    return result


def normal(mode):
    if mode == "Z":
        src = Source()
        for d, tag in enumerate(("TEP", "HAI")):
            panel = src.panel("select", d)
            yield tag, src.windows(d, *zip(*panel), role="select"), np.array(panel)
    for name in tasks() if mode == "Z" else ["PSM"]:
        z = Target(name).normal()[1]
        ids = np.linspace(191, len(z) - 1, min(128, len(z) - 191), dtype=int)
        yield name, gather(z, ids, "cpu").numpy(), ids


@torch.no_grad()
def panel(m, data):
    records = []
    masks = evaluation_masks(data.shape[-1], "cuda")
    total = np.zeros(7)
    for w in torch.as_tensor(data, device="cuda", dtype=torch.float32).split(16):
        y = w.mT
        stats = []
        for mask in masks:
            h = mask.expand(len(w), -1, -1)
            out = m(w, h, diagnose=True, loss=False)
            past, own, joint = [
                out[k].flatten(-2) for k in ("past", "own", "reconstruction")
            ]
            stats.append(torch.stack([past, own, joint, y - joint], -1))
            # Test the strongest non-self in-view predictor on held-out visible suffixes.
            # Both selection and held-out risk are diagnostic, never used in detection.
            for hidden, u in zip((h, ~h), out["views"]):
                valid = ~hidden.repeat_interleave(16, -1)
                value = (
                    y - u["past"].flatten(-2) if m.cell in ("C", "D") else y
                ) * valid
                z, j, r, _, slope, intercept = best(
                    statistics(value, valid, m.read.offset)
                )
                send, seen = driver(value, valid, m.read.offset, j, 160)
                keep = valid[..., 160:] & seen & (z > 0)[..., None]
                true = value[..., 160:]
                # Compare with receiver prefix mean on exactly the same suffix samples.
                mean = value[..., :160].sum(-1) / valid[..., :160].sum(-1).clamp_min(1)
                diff = (true - mean[..., None]) ** 2
                err = (true - intercept[..., None] - slope[..., None] * send) ** 2
                total += (
                    torch.stack(
                        [
                            keep.sum(),
                            (keep * diff).sum(),
                            (keep * err).sum(),
                            r.abs().sum(),
                            (z > 0).sum(),
                            ((j % 7 == 0) & (z > 0)).sum(),
                            valid[..., 160:].sum(),
                        ]
                    )
                    .double()
                    .cpu()
                    .numpy()
                )
        records.append(torch.stack(stats, 1).cpu().numpy())
    arr = np.concatenate(records)
    y = data.transpose(0, 2, 1)[:, None]
    result = dict(zero=np.mean(y**2, dtype=float) ** 0.5)
    for i, k in enumerate(("past", "own", "joint")):
        result[k] = np.mean((arr[..., i] - y) ** 2, dtype=float) ** 0.5
        result[k + "_last"] = (
            np.mean((arr[:, :, :, -1, i] - y[..., -1]) ** 2, dtype=float) ** 0.5
        )
    n, base, res, rs, obs, sync, visible = total
    result.update(
        pairs=n,
        coverage=n / visible,
        rho=rs / obs,
        synchronous=sync / obs,
        suffix_skill=1 - res / base,
        change=np.abs(arr[..., 2] - arr[..., 1]).mean(),
    )
    return result, arr


def run(cell, mode):
    old.setup(2025)
    p = Run.endpoint(
        cell, "source" if mode == "Z" else mode, "PSM" if mode == "U" else None
    ) / ("selected.pt" if mode == "Z" else "final.pt")
    m, ck = load(p)
    root = OUT / "normal" / (cell + mode)
    root.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    diagnostics = []
    for name, data, ids in normal(mode):
        result, arr = panel(m, data)
        if not diagnostics:
            checks = check(m, torch.as_tensor(data[:4], device="cuda"))
            write(
                root / "checks.json",
                dict(**checks, ar=m.read.ar.weight.flatten().tolist(), model=digest(p)),
            )
        diagnostics.append(dict(cell=cell, mode=mode, task=name, n=len(data), **result))
        np.savez(root / (name + ".npz"), index=ids, values=arr)
    pd.DataFrame(diagnostics).to_csv(root / "normal.csv", index=False)
    print(cell, mode, time.monotonic() - t, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
