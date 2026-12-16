"""Recover missing local statistics only. The neural detectors are never run here."""

import sys
import time

import numpy as np
import torch

from ..relation_evidence import BS, LAGS, evaluation_masks, feature
from .common import (
    LAYER,
    OLD,
    OUT,
    PLAN,
    SEEDS,
    WIDTHS,
    archive,
    axis,
    bank,
    cfg,
    close,
    digest,
    entries,
    factors,
    signal,
    table,
    tasks,
)


def real(task):
    """Evaluate the union of matched endpoint IDs once, without event information."""
    from ..data import gather

    x = signal(task)
    lo, hi, panels = axis(task)
    needed = []
    for panel in panels:
        with np.load(PLAN / f"{task}_{panel}.npz") as plan:
            ok = plan["dist"] <= max(WIDTHS)
            needed.extend([plan["case"][ok], plan["ctl"][ok]])
    ends = np.unique(np.concatenate(needed))
    assert lo <= ends[0] and ends[-1] < hi
    u = np.concatenate([bank(row["file"]) for row in entries(task)])
    assert len(u) == hi - lo
    all_views = []
    for i in range(0, len(ends), BS):
        trace = {}
        feature(gather(x, ends[i : i + BS]), trace=trace)
        all_views.append(trace["views"].cpu().numpy())
    views = np.concatenate(all_views)
    err = close(np.sqrt((views.mean(1) ** 2).mean(1)), u[ends - lo], 2e-5)
    sha = archive(LAYER / (task + ".npz"), ends=ends, views=views)
    return dict(
        part=task,
        unique=len(ends),
        requests=sum(map(len, needed)),
        sha=sha,
        max_error=err,
    )


def syn_view(x, order, lag):
    """Receiver IDs select diagnostic coordinates only after feature() returns."""
    views = []
    for a in range(0, len(x), 128):
        trace = {}
        feature(
            torch.as_tensor(x[a : a + 128], device="cuda", dtype=torch.float32),
            trace=trace,
        )
        views.append(trace["views"].cpu().numpy())
    v = np.concatenate(views)
    receiver, sender = order[:, 4], order[:, 0]
    m = evaluation_masks(8).numpy()
    hidden = m[:, receiver, -1].T
    src = m[:, sender, :].transpose(1, 0, 2)[:, :, (np.arange(176, 192) - lag) // 16]
    visible = src != hidden[..., None]
    return dict(
        view=v[np.arange(len(v)), :, receiver, :],
        u=np.sqrt((v.mean(1) ** 2).mean(1)),
        support=visible.sum(2),
        visible=visible[:, :, -1],
    )


def validate_syn(data, k):
    """Recompose the stored R, E and Uniform columns on both axes."""
    errors = []
    for seed in SEEDS:
        q, mult, w = factors(seed)
        path = OLD / "mechanism" / f"controlled{seed}_{k}.npz"
        with np.load(path) as z:
            for name in ("weak", "timing0", "timing1", "timing2"):
                out = (
                    np.concatenate([z["normal"][None], z["weak"]])
                    if name == "weak"
                    else z[name]
                )
                local = data[name + "_view"].mean(2)
                f = np.stack([local, data[name + "_u"]], axis=2) / q
                r, r0 = f @ w, f.mean(-1)
                errors.append(
                    dict(
                        seed=seed,
                        layer=k,
                        panel=name,
                        sha=digest(path),
                        relation_error=close(r, out[:, :, 3, :]),
                        mixed_error=close(out[:, :, 0, :] + mult * r, out[:, :, 4, :]),
                        uniform_error=close(
                            out[:, :, 0, :] + mult * r0, out[:, :, 5, :]
                        ),
                    )
                )
    return errors


def syn(k):
    from .. import guided_synthetic as g

    if len(g.timing.BANKS) == 2:
        g.timing.BANKS = (*g.timing.BANKS, ("confirm", 2026135000, 2026136000))
        g.timing.CLEAN = (*g.timing.CLEAN, 2026137000)
    lag, sigma = g.STRATA[k]
    data = dict(lag=lag, noise=sigma)

    def pack(prefix, cells, order):
        pieces = [syn_view(z, order, lag) for z in cells]
        for key in ("view", "u"):
            data[prefix + "_" + key] = np.stack([p[key] for p in pieces])
        for key in ("visible", "support"):
            data[prefix + "_" + key] = pieces[0][key]
            assert all(np.array_equal(p[key], pieces[0][key]) for p in pieces)

    x, p = g.batch(65000000 + k * 100000, 1024, k)
    pack(
        "weak", [x] + [g.edit(x, p[:, [0, 4]], s * 0.35 * sigma, 8) for s in (1, -1)], p
    )
    for i in range(3):
        cells, perm, *_ = g.timing.inputs(i, lag, sigma)
        pack(f"timing{i}", cells[:4], perm.argsort(1))
    errors = validate_syn(data, k)
    sha = archive(LAYER / f"synthetic{k}.npz", **data)
    table(f"rebuild_{k}", errors, OUT / "shards")
    return dict(
        part=f"synthetic{k}",
        unique=3 * 1024 + 3 * 4 * 96,
        requests=3 * (3 * 1024 + 3 * 4 * 96),
        sha=sha,
        max_error=max(row["mixed_error"] for row in errors),
    )


def holdout():
    from ..data import gather
    from ..guided_real import source_blocks

    record, ends = list(source_blocks())[-1]
    xs = gather(record, ends)
    n = len(ends)
    assert n == 510
    data = []
    clipping = []
    for x in xs.split(32):
        u = feature(x, pair=True)
        v, diagnostic = holdout_views(x)
        clipping.append(diagnostic)
        close(v.mean(2).square().mean(2).sqrt().cpu().numpy(), u.cpu().numpy(), 2e-5)
        data.append((u.cpu().numpy(), v.cpu().numpy()))
    u, views = [np.concatenate(t) for t in zip(*data)]
    z = np.concatenate(clipping)
    kept = z[..., 0] > 0
    clipped = (z[..., 1] > 0) | (z[..., 2] > 0)
    assert np.max(abs(z[..., 3])) < 1e-9
    assert np.max(abs(z[..., 4] - z[..., 5])) < 1e-8
    table(
        "holdout_identity",
        [
            dict(
                n_blocks=len(z),
                n_valid_views=int(kept.sum()),
                n_clip=int((clipped & kept).sum()),
                original_clip=(z[..., 1] > 0)[kept].mean(),
                reverse_clip=(z[..., 2] > 0)[kept].mean(),
                clip_either=clipped[kept].mean(),
                max_preclip_gap=abs(z[..., 3]).max(),
                postclip_gap=z[..., 4][kept].mean(),
                max_excess_identity_error=abs(z[..., 4] - z[..., 5]).max(),
                changed_without_clip=(abs(z[..., 4][kept & ~clipped]) > 1e-9).sum(),
                changed_with_clip=(abs(z[..., 4][kept & clipped]) > 1e-9).sum(),
            )
        ],
    )
    errors = []
    for seed in SEEDS:
        q, _, w = factors(seed)
        c = cfg(seed)
        scores = (u / q) @ w
        gap = np.diff(scores, axis=1)
        errors += [
            close(gap.mean(), c["holdout_gap"]),
            close((gap > 0).mean(), c["holdout_wins"]),
            close(
                np.sort(scores[:, 0])[int(np.ceil(0.95 * (n + 1))) - 1],
                c["thresholds"]["relation"],
            ),
        ]
    sha = archive(LAYER / "HAI.npz", u=u, views=views, ends=ends)
    return dict(part="HAI", unique=n, requests=3 * n, sha=sha, max_error=max(errors))


def holdout_views(x):
    """Expose both halves of the old pair-only operation, verified against feature(pair=True)."""
    from ..guided_model import best, driver, statistics

    b, t, c = x.shape
    m = evaluation_masks(c, x.device)
    valid = (
        (~torch.cat([m, ~m]).repeat_interleave(16, -1))
        .expand(b, -1, -1, -1)
        .reshape(-1, c, t)
    )
    y = x.mT[:, None].expand(-1, 10, -1, -1).reshape(-1, c, t) * valid
    offset = (
        torch.arange(t, device=x.device) - torch.tensor(LAGS, device=x.device)[:, None]
    )
    _, j, rho, _, beta, intercept = best(statistics(y, valid, offset))
    sx, ok = driver(y, valid, offset, j, 176)
    yy = y[..., :160]
    n = valid[..., :160].sum(-1).clamp_min(1)
    var = yy.square().sum(-1) / n - (yy.sum(-1) / n).square()
    sd = (var.clamp_min(0) * (1 - rho.square()) + 0.05**2).sqrt()
    target = x.mT[:, None, :, -16:].expand(-1, 10, -1, -1).reshape(-1, c, 16)
    order = torch.arange(16, device=x.device).expand_as(ok)
    pos = torch.where(ok, order, 16).sort(-1).values
    rev = pos.gather(-1, (ok.sum(-1, keepdim=True) - ok.long().cumsum(-1)).clamp(0, 15))
    gg = []
    info = []
    for sender in (sx, sx.gather(-1, rev.clamp_max(15))):
        # Algebra check in double precision; these numbers never enter a score.
        raw = (
            (
                target.double()
                - intercept.double()[..., None]
                - beta.double()[..., None] * sender.double()
            )
            / sd.double()[..., None]
        ) * ok

        def selected(value):
            a, b1 = value.reshape(b, 10, c).chunk(2, 1)
            return torch.where(m[None, :, :, -1], a, b1)

        info.append(
            tuple(
                selected(t)
                for t in (
                    raw.sum(-1),
                    raw.clamp(-8, 8).sum(-1),
                    (raw - raw.clamp(-8, 8)).sum(-1),
                    (raw.abs() > 8).any(-1),
                )
            )
        )
        d = (
            (target - intercept[..., None] - beta[..., None] * sender) / sd[..., None]
        ).clamp(-8, 8) * ok
        components = torch.stack(
            [
                d[..., -1].abs(),
                d.abs().mean(-1),
                d.sum(-1).abs() / 4,
                (d.diff(dim=-1).abs() * (ok[..., 1:] & ok[..., :-1])).mean(-1),
            ],
            -1,
        )
        a, h = (components * rho.square()[..., None]).reshape(b, 10, c, 4).chunk(2, 1)
        gg.append(torch.where(m[None, :, :, -1:], a, h))
    (u0, s0, x0, c0), (u1, s1, x1, c1) = info
    valid = selected(ok.any(-1) & (rho != 0))
    weight = selected(rho.double().square()) / 4
    fields = [
        valid,
        c0,
        c1,
        u1 - u0,
        weight * (s1.abs() - s0.abs()),
        weight * ((u0 - x1).abs() - (u0 - x0).abs()),
    ]
    return torch.stack(gg, 1), torch.stack(fields, -1).cpu().numpy()


@torch.no_grad()
def run(i, n):
    torch.set_num_threads(1)
    rows = []
    jobs = (
        [("real", task) for task in tasks()]
        + [("syn", k) for k in range(6)]
        + [("holdout", None)]
    )
    for what, item in jobs[i::n]:
        start = time.monotonic()
        if what == "real":
            row = real(item)
        elif what == "syn":
            row = syn(item)
        else:
            row = holdout()
        torch.cuda.synchronize()
        row.update(
            seconds=time.monotonic() - start,
            gpu=torch.cuda.get_device_name(),
            peak_bytes=torch.cuda.max_memory_allocated(),
            worker=i,
        )
        torch.cuda.reset_peak_memory_stats()
        rows.append(row)
        print(
            row["part"],
            row["unique"],
            row["max_error"],
            round(row["seconds"], 2),
            flush=True,
        )
    table(f"extraction_{i}", rows, OUT / "shards")


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
