"""Same information masks for learned models and a window-fitted lag regression."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from .interval_relation import sample, setup, source
from .model import LAGS, evaluation_masks
from .weak_readout import edit, STRATA, SHA, GRID, digest

LENGTHS = (1, 2, 4, 8, 16, 32)
PRIMARY = (0.35, 8)
NETWORKS = ("frozen", "trained")


def regression(x, mask):
    # x is B,C,T. Ten separate input views (no merged predictions).
    _, c, t = x.shape
    hidden = torch.cat([mask, ~mask], 0)
    valid = (~hidden).float()
    visible = x[:, None].masked_fill(hidden, 0.0)
    coords = (
        torch.arange(t, device=x.device)[None, :]
        - torch.tensor(LAGS, device=x.device)[:, None]
    )
    loc = coords.clamp_min(0)
    src = valid[:, :, loc].transpose(1, 2) * (coords >= 0)[:, None, :]
    past = visible[:, :, :, loc].transpose(2, 3) * (coords >= 0)[:, None, :]
    # Matrices end in receiver x sender, for each view and lag.
    v = valid[:, None]
    y = visible[:, :, None]
    n = v @ src.mT
    inv = n.clamp_min(1).reciprocal()
    sx = v @ past.mT
    sy = y @ src.mT
    xx = v @ past.square().mT - sx.square() * inv
    yy = y.square() @ src.mT - sy.square() * inv
    xy = y @ past.mT - sx * sy * inv
    corr = (xy / (xx * yy).clamp_min(1e-12).sqrt()).abs().clamp_max(0.999999)
    ok = (
        (n >= 16)
        & (xx > 1e-7)
        & (yy > 1e-7)
        & ~torch.eye(c, device=x.device, dtype=torch.bool)
    )
    evidence = (n - 3).clamp_min(0).sqrt() * torch.atanh(corr)

    def flatten(a):
        return a.transpose(2, 3).flatten(-2)

    val, ix = flatten(evidence.masked_fill(~ok, -1.0)).max(-1, keepdim=True)

    def pick(a):
        return torch.gather(flatten(a), -1, ix)

    slope = pick(xy / xx.clamp_min(1e-7))
    intercept = pick((sy - sx * (xy / xx.clamp_min(1e-7))) * inv)

    def at(a):
        return (
            a.flatten(-3, -2)
            .expand(len(x), -1, -1, -1)
            .gather(2, ix.expand(-1, -1, -1, t))
        )

    available = (val >= 4) & (at(src) > 0)
    hat = torch.where(available, at(past) * slope + intercept, 0.0)

    def choose(a):
        return torch.where(mask, a[:, :5], a[:, 5:])

    return (
        choose(hat),
        choose(ix.expand_as(hat)),
        choose((val >= 4).expand_as(hat)),
        choose(slope.expand_as(hat)),
    )


def reference(x, order, mask, lag):
    # No look ahead. One sender per normal follower, all other outputs zero.
    b = torch.arange(len(x), device=x.device)[:, None]
    d, f = order[:, :4], order[:, 4:]
    v = (mask[:, f, lag:] != mask[:, d, :-lag]).transpose(0, 1)
    mu = torch.zeros((len(x), 5, 8, 192), device=x.device)
    drivers = x[b, d, :-lag]
    mu.transpose(1, 2)[b, f, :, lag:] = 0.8 * torch.where(
        v.transpose(1, 2), drivers[:, :, None], 0.0
    )
    return mu


def detail(x, hat, order, mask, lag, sel=None):
    ix = torch.arange(len(x), device=x.device)
    d = order[:, 0]
    f = order[:, 4]
    ok = (mask[:, f, lag:] != mask[:, d, :-lag]).transpose(0, 1)
    a = x[ix, d, :-lag][:, None, :].expand_as(ok)
    y = x[ix, f, lag:][:, None, :].expand_as(ok)
    h = hat[ix, :, f, lag:]
    fields = []
    for status in (ok, ~ok):
        w = status.float()
        r = y - h
        fields.extend(
            [
                (z * w).sum((1, 2))
                for z in (torch.ones_like(y), a, a * a, h, a * h, r, r * r)
            ]
        )
    if sel is not None:
        idx, active, slope = [z[ix, :, f, lag:] for z in sel]
        exact = (idx == (LAGS.index(lag) * 8 + d[:, None, None])) & active
        fields.extend([(ok * z).sum((1, 2)) for z in (active, exact, slope * exact)])
    return torch.stack(fields, 1)


def intervention(model, batch, masks):
    preds = []
    local = []
    off = []
    for m in masks:
        output = model(batch, m[None].expand(len(batch), -1, -1), loss=False)
        preds.append(output["reconstruction"].flatten(-2))
        local.append(output["local"][:, :, -1, -1])
        off.append(output["score"])
    return torch.stack(preds, 1), torch.stack(local).mean(0), torch.stack(off).mean(0)


def pack(x, hat, extra):
    r = x[:, None, :, -32:] - hat[..., -32:]
    sums = r.mean(1).flip(-1).cumsum(-1)[..., [lth - 1 for lth in LENGTHS]]
    out = [sums.flatten(1), r[..., -1].abs().mean(1)]
    if extra:
        out.extend([extra[0], extra[1][:, None]])
    return torch.cat(out, 1)


def collect(x, order, model, kind, masks, lag, diagnose):
    mask = masks.repeat_interleave(16, dim=-1)
    scores = []
    stats = []
    for y, o in zip(x.split(128), order.split(128)):
        sel = None
        extra = None
        if kind in NETWORKS:
            hat, *extra = intervention(model, y, masks)
        elif kind == "regression":
            hat, *sel = regression(y.mT, mask)
        else:
            assert kind == "oracle"
            hat = reference(y.mT, o, mask, lag)
        scores.append(pack(y.mT, hat, extra))
        if diagnose:
            stats.append(detail(y.mT, hat, o, mask, lag, sel))
    out = torch.cat(scores).cpu().numpy()
    assert np.isfinite(out).all()
    return out, torch.cat(stats).cpu().numpy() if stats else None


def load_model(kind, seed, root, out):
    if kind not in NETWORKS:
        assert seed == 0
        return None, "known" if kind == "oracle" else "per-window"
    model = source(root, seed)
    key = SHA[seed]
    if kind == "trained":
        path = out / str(seed) / "selected.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["parent"] == key and state["seed"] == seed
        model.load_state_dict(state["model"])
        key = digest(path)
    return model.requires_grad_(False), key


@torch.inference_mode()
def run(root, out, kind, seed, ks):
    setup(seed)
    model, key = load_model(kind, seed, root, out)
    masks = evaluation_masks(8, "cuda")
    path = out / "scores" / f"{kind}{seed}"
    path.mkdir(exist_ok=True, parents=True)
    for k in ks:
        lag, sigma = STRATA[k]
        start = time.monotonic()
        target = path / f"{k}.json"
        if target.exists():
            assert json.loads(target.read_text())["checkpoint"] == key
            continue
        hashes = {}
        for role in ("scale", "cal", "history", "test"):
            data, order = sample(role, k)
            ids = order[:, [0, 4]]
            o = torch.tensor(order, device="cuda")
            cases = [(0.0, 1)]
            if role == "history":
                cases.append(PRIMARY)
            if role == "test":
                cases.extend([(a * sign, n) for a, n in GRID for sign in (1, -1)])
            rows = []
            for j, (a, length) in enumerate(cases):
                x = torch.as_tensor(edit(data, ids, a * sigma, length), device="cuda")
                sc, diagnostic = collect(
                    x, o, model, kind, masks, lag, role == "test" and j == 0
                )
                rows.append(sc)
                if diagnostic is not None:
                    stats = diagnostic
            bank = path / f"{k}_{role}.npz"
            np.savez(
                bank,
                ids=ids,
                cases=cases,
                values=np.stack(rows),
                **({"stats": stats} if role == "test" else {}),
            )
            hashes[role] = digest(bank)
            print(kind, seed, k, role, round(time.monotonic() - start, 2), flush=True)
        target.write_text(
            json.dumps(
                dict(
                    seed=seed,
                    kind=kind,
                    checkpoint=key,
                    seconds=time.monotonic() - start,
                    hashes=hashes,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=(*NETWORKS, "regression", "oracle"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--ks", type=int, nargs="+", default=list(range(6)))
    parser.add_argument("--out", type=Path, default=Path("interval"))
    parser.add_argument("--root", type=Path, default=Path("results"))
    run(**vars(parser.parse_args()))
