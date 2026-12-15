"""Extra response evidence. Feature banks do not require labels or fitted neural states."""

import sys
import time
from pathlib import Path
import numpy as np
import torch

from .guided_model import statistics, best, driver
from .model import evaluation_masks, LAGS


OUT = Path("results/lag_masked_relation_evidence_v1")
SEEDS = (2025, 2026, 2027)
BS = 64


def feature(x, pair=False, local=False, *, trace=None):
    """x = (batch,192,C). The target patch enters only as held-out evidence."""
    b, t, c = x.shape
    assert t == 192
    m = evaluation_masks(c, x.device)
    mask = torch.cat((m, ~m)).repeat_interleave(16, -1)
    valid = (~mask).expand(b, -1, -1, -1).reshape(-1, c, t)
    y = x.mT[:, None].expand(-1, 10, -1, -1).reshape(-1, c, t) * valid
    offset = (
        torch.arange(t, device=x.device) - torch.tensor(LAGS, device=x.device)[:, None]
    )
    _, j, rho, _, beta, intercept = best(statistics(y, valid, offset))
    sx, ok = driver(y, valid, offset, j, 176)
    n = valid[..., :160].sum(-1).clamp_min(1)
    yy = y[..., :160]
    var = yy.square().sum(-1) / n - (yy.sum(-1) / n).square()
    sd = (var.clamp_min(0) * (1 - rho.square()) + 0.05**2).sqrt()
    target = x.mT[:, None, :, -16:].expand(-1, 10, -1, -1).reshape(-1, c, 16)

    def compute(sender):
        delta = (
            (target - intercept[..., None] - beta[..., None] * sender) / sd[..., None]
        ).clamp(-8, 8) * ok
        z = torch.stack(
            [
                delta[..., -1].abs(),
                delta.abs().mean(-1),
                delta.sum(-1).abs() / 4,
                (delta.diff(dim=-1).abs() * (ok[..., 1:] & ok[..., :-1])).mean(-1),
            ],
            -1,
        )
        z = z * rho.square()[..., None]
        left, right = z.reshape(b, 10, c, 4).chunk(2, 1)
        views = torch.where(m[None, :, :, -1:], left, right)
        if trace is not None:
            assert not pair
            left_id, right_id = j.reshape(b, 10, c).chunk(2, 1)
            trace.update(
                views=views, candidate=torch.where(m[None, :, :, -1], left_id, right_id)
            )
        z = views.mean(1)
        return z if local else z.square().mean(1).sqrt()

    clean = compute(sx)
    if not pair:
        return clean
    # Reverse the sequence of available values only, keeping exact support.
    order = torch.arange(16, device=x.device).expand_as(ok)
    pos = torch.where(ok, order, 16).sort(-1).values
    rev = pos.gather(-1, (ok.sum(-1, keepdim=True) - ok.long().cumsum(-1)).clamp(0, 15))
    proxy = sx.gather(-1, rev.clamp_max(15))
    return torch.stack([clean, compute(proxy)], 1)


@torch.no_grad()
def collect(path, get, a, b, pair=False, **meta):
    from .data import write, digest

    start = time.monotonic()
    parts = []
    for i in range(a, b, BS):
        parts.append(feature(get(np.arange(i, min(b, i + BS))), pair))
    values = torch.cat(parts).cpu().numpy()
    assert np.isfinite(values).all()
    np.save(path, values)
    write(
        path.with_suffix(".json"),
        dict(
            start=int(a),
            stop=int(b),
            seconds=time.monotonic() - start,
            sha=digest(path),
            **meta,
        ),
    )
    print(path, values.shape, round(time.monotonic() - start, 2), flush=True)


def banks(gpu):
    from .data import Source
    from .innovation_real import entries
    from .time_adapt import Pool

    OUT.mkdir(exist_ok=True, parents=True)
    if gpu < 2:
        domain = ["PSM", "SMD"][gpu]
        p = Pool(domain)
        collect(OUT / (domain + "_adapt.npy"), p.get, 0, 32000, True, plan=p.identity)
    for i, seed in enumerate(SEEDS):
        for d in (0, 1):
            if (2 * i + d + 2) % 4 != gpu:
                continue
            s = Source()
            q, sha = s.schedule(seed, "adapt", 2000, 8)

            def get(idx):
                return torch.as_tensor(
                    s.windows(d, q[f"id{d}"].ravel()[idx], q[f"end{d}"].ravel()[idx]),
                    device="cuda",
                )

            collect(OUT / f"fit{seed}_{d}.npy", get, 0, 16000, True, plan=sha)
    for task, get, panels, identity in entries("Z"):
        a = min(a for a, b in panels.values())
        b = max(b for a, b in panels.values())
        for lo in range(a, b, 16000):
            path = OUT / f"test_{task}_{lo}.npy"
            if path.with_suffix(".json").exists():
                continue
            try:
                path.with_suffix(".claim").touch(exist_ok=False)
            except FileExistsError:
                continue
            collect(path, get, lo, min(b, lo + 16000), input=identity, panels=panels)


if __name__ == "__main__":
    banks(int(sys.argv[1]))
