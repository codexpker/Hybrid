"""Matched normal continuation. Generator metadata never enters the optimizer."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from .model import MaskedDetector, mask_pair, evaluation_masks
from .weak_readout import SHA, STRATA, digest

ROLES = {
    "select": (55000000, 256),
    "scale": (56000000, 2048),
    "cal": (57000000, 2048),
    "test": (58000000, 1024),
    "history": (41000000, 1024),
}


def batch(start, n, k):
    lag, sigma = STRATA[k]
    xx = []
    orders = []
    for i in range(start, start + n):
        rng = np.random.default_rng(i)
        d = rng.normal(size=(384, 4))
        f = 0.8 * np.roll(d, lag, axis=0) + sigma * rng.normal(size=d.shape)
        p = rng.permutation(8)
        xx.append(np.column_stack([d, f])[-192:, p])
        orders.append(p.argsort())
    return np.stack(xx), np.stack(orders)


def sample(role, k):
    start, n = ROLES[role]
    return batch(start + (10000 if role == "history" else 100000) * k, n, k)


def source(root, seed):
    path = (
        root
        / (
            "lag_masked_range_restoration_v1/models"
            if seed == 2025
            else f"lag_masked_range_confirmation_v1/models/{seed}"
        )
        / "C/source/selected.pt"
    )
    assert digest(path) == SHA[seed]
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["arm"] == "full" and ck["model_type"] == "range_restored"
    model = MaskedDetector("full", restore_range=True)
    model.load_state_dict(ck["model"])
    return model.cuda().eval()


def setup(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False


@torch.no_grad()
def validate(model, val):
    stats = []
    for k, (x, d, f) in enumerate(val):
        lag, sig = STRATA[k]
        total = []
        pairs = []
        ix = torch.arange(len(x), device=x.device)
        for m in evaluation_masks(8, x.device):
            pred = torch.cat(
                [
                    model(y, m.expand(len(y), -1, -1), loss=False)[
                        "reconstruction"
                    ].flatten(-2)
                    for y in x.split(128)
                ]
            )
            total.append((pred - x.mT).square().mean())
            t = torch.arange(lag, 192, device=x.device)
            ok = m[f[:, None], t // 16] != m[d[:, None], (t - lag) // 16]
            pairs.append(
                torch.stack(
                    [
                        x[ix[:, None], t - lag, d[:, None]][ok],
                        x[ix[:, None], t, f[:, None]][ok],
                        pred[ix[:, None], f[:, None], t][ok],
                    ]
                )
            )
        a, b, c = torch.cat(pairs, 1)
        gain = ((a - a.mean()) * (c - c.mean())).sum() / (a - a.mean()).square().sum()
        stats.append(
            dict(
                lag=lag,
                sigma=sig,
                mse=float(torch.stack(total).mean()),
                visible_rmse=float((b - c).square().mean().sqrt()),
                gain=float(gain),
            )
        )
    return stats


def train(root, out, seed):
    setup(seed)
    m = source(root, seed)
    path = out / str(seed)
    path.mkdir(exist_ok=True, parents=True)
    assert not (path / "curve.jsonl").exists()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    stream = torch.Generator(device="cuda").manual_seed(62000000 + seed)
    val = []
    for k in range(6):
        x, order = sample("select", k)
        val.append(
            (
                torch.tensor(x, device="cuda", dtype=torch.float32),
                torch.tensor(order[:, 0], device="cuda"),
                torch.tensor(order[:, 4], device="cuda"),
            )
        )
    best = np.inf
    now = time.monotonic()
    chunk = []
    for step in range(4001):
        if step:
            x = np.concatenate(
                [
                    batch(
                        51000000
                        + 1000000 * (seed - 2025)
                        + 100000 * k
                        + 8 * (step - 1),
                        8,
                        k,
                    )[0]
                    for k in range(6)
                ]
            )
            x = torch.as_tensor(x, dtype=torch.float32, device="cuda")
            opt.zero_grad(set_to_none=True)
            pred = m(x, mask_pair(len(x), 8, stream, device="cuda"))
            pred["loss"].backward()
            norm = torch.nn.utils.clip_grad_norm_(
                m.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            chunk.append(
                [float(pred[q].detach()) for q in ("loss", "mse", "contrast")]
                + [float(norm)]
            )
        if step % 200 == 0:
            result = validate(m, val)
            risk = float(np.mean([a["mse"] for a in result]))
            assert np.isfinite(risk)
            if risk < best or step == 4000:
                state = dict(
                    seed=seed,
                    parent=SHA[seed],
                    step=step,
                    model=m.state_dict(),
                    validation=risk,
                    **(
                        {"model_type": m.model_type}
                        if getattr(m, "cell", None) == "Own"
                        else {}
                    ),
                )
                if risk < best:
                    best = risk
                    torch.save(state, path / "selected.pt")
                if step == 4000:
                    torch.save(state, path / "final.pt")
            record = dict(
                seed=seed,
                step=step,
                risk=risk,
                train=np.mean(chunk, axis=0).tolist() if chunk else None,
                seconds=time.monotonic() - now,
                conditions=result,
            )
            with (path / "curve.jsonl").open("a") as handle:
                print(json.dumps(record), file=handle)
            print(seed, step, risk, best, record["seconds"], flush=True)
            chunk = []
    print("selected", digest(path / "selected.pt"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=SHA)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("interval"))
    train(**vars(p.parse_args()))
