"""Frozen paired weak-shift diagnostic. No target readers or optimization."""

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np


SHA = {
    2025: "f1a721c7a2c6550aca4008ed382600dc5fbbb1e56335d54ea3a1691d85d7baa0",
    2026: "bf5ed833e3db4474bc396f08ce64c2368e309e5a54ba6ce4f7408d6d7012914b",
    2027: "250764f14310ed999002081f10af7bd06057717c51cc2a938c0d2e135d1e8a63",
}
STRATA = list(itertools.product((4, 8, 16), (0.04, 0.4)))
GRID = list(itertools.product((0.1, 0.2, 0.35, 0.5, 0.75, 1.0), (1, 2, 4, 8, 16, 32)))
READ = ("endpoint", "mean16", "top4", "mean32")
OLD = (
    ("archived_exposed", 680001, 192),
    ("resampled_same_assumptions_exposed", 848021, 192),
    ("fixed_same_process_warmup_discarded", 2026120500, 384),
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def base(start, count, lag, sigma, length=384):
    """Keep float64 until after editing. Cross-check both original generator calls."""
    xs, ids = [], []
    for s in range(start, start + count):
        rng = np.random.default_rng(s)
        drive = rng.normal(size=(length, 4))
        follow = (
            0.8 * np.roll(drive, lag, axis=0) + rng.normal(size=(length, 4)) * sigma
        )
        perm = rng.permutation(8)
        x = np.column_stack((drive, follow))[-192:, perm].copy()
        ids.append([int(np.where(perm == c)[0][0]) for c in (0, 4)])
        xs.append(x)
    return np.stack(xs), np.asarray(ids)


def edit(x, ids, amount, length):
    out = x.copy()
    out[np.arange(len(x)), -length:, ids[:, 1]] += amount
    return out.astype("float32")


def validate(x, ids, start, lag, sigma, n):
    from hybrid_tsad.native_fraction.receiver_probe import generate

    for target in ("clean", "weak"):
        modified = edit(x, ids, 0.35 * sigma if target == "weak" else 0, 8)
        for j, record in enumerate(modified):
            y, s, r = generate(start + j, lag, sigma, target, n=n)
            assert (s, r) == tuple(ids[j]) and np.array_equal(y[-192:], record)


def score(model, x, device, batch):
    """Return per-channel × four rules, official system scores, endpoint components."""
    import torch
    from hybrid_tsad.lag_masked.model import evaluation_masks

    masks = evaluation_masks(x.shape[2], device)
    outputs = []
    for a in torch.as_tensor(x, device=device).split(batch):
        scores, loc, res = [], [], []
        for m in masks:
            y = model(a, m[None].expand(len(a), -1, -1), loss=False)
            scores.append(y["score"])
            loc.append(y["local"][:, :, -2:].flatten(-2))
            res.append(a[:, -1, :] - y["reconstruction"][:, :, -1, -1])
        local = torch.stack(loc).mean(0)
        last = local[:, :, -16:]
        ch = torch.stack(
            [
                last[:, :, -1],
                last.mean(-1),
                last.topk(4, dim=-1).values.mean(-1),
                local.mean(-1),
            ],
            -1,
        )
        system = ch.mean(1)
        official = torch.stack(scores).mean(0)
        system[:, 0] = official
        signed = torch.stack(res)
        outputs.append(
            torch.cat([ch.flatten(1), system, signed.mean(0), signed.abs().mean(0)], 1)
        )
    z = torch.cat(outputs).cpu().numpy()
    assert np.isfinite(z).all()
    channels = z[:, :32].reshape(-1, 8, 4)
    np.testing.assert_allclose(channels.mean(1), z[:, 32:36], rtol=2e-6, atol=2e-6)
    return z


def infer(seed, root, out, batch, device):
    import torch
    from hybrid_tsad.lag_masked.model import MaskedDetector

    frozen_score = torch.inference_mode()(score)
    torch.set_num_threads(1)
    if seed == 2025:
        r = root / "lag_masked_range_restoration_v1"
        path = r / "models/C/source/selected.pt"
        old = r / "diagnostics/diagnose_C_Z/mechanism/scores.npz"
    else:
        r = root / "lag_masked_range_confirmation_v1"
        path = r / "models" / str(seed) / "C/source/selected.pt"
        old = r / "mechanisms" / str(seed) / "C/scores.npz"
    assert digest(path) == SHA[seed]
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["arm"] == "full" and ck["model_type"] == "range_restored"
    model = MaskedDetector("full", restore_range=True)
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    dst = out / str(seed)
    dst.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    ref = np.load(old)
    err, wins = 0.0, 0
    for k, (lag, sigma) in enumerate(STRATA):
        pack = {}
        for bank, start, n in OLD:
            x, ids = base(start, 96, lag, sigma, n)
            validate(x, ids, start, lag, sigma, n)
            pack[bank + "_ids"] = ids
            for label in ("clean", "weak"):
                y = edit(x, ids, 0.35 * sigma if label == "weak" else 0, 8)
                z = frozen_score(model, y, device, batch)
                wins += len(z)
                pack[bank + "_" + label] = z
                for key, vec in (("variables", z[:, :32:4]), ("system", z[:, 32])):
                    truth = ref[f"{bank}_{lag}_{sigma}_{label}_{key}"]
                    np.testing.assert_allclose(truth, vec, atol=1e-5, rtol=1e-5)
                    err = max(err, float(abs(truth - vec).max()))
        print("verified", seed, lag, sigma, err, flush=True)
        x, ids = base(31000000 + k * 10000, 2048, lag, sigma)
        pack["fit_ids"] = ids
        pack["fit"] = frozen_score(model, x.astype("float32"), device, batch)
        wins += len(x)
        start = 41000000 + k * 10000
        x, ids = base(start, 1024, lag, sigma)
        validate(x, ids, start, lag, sigma, 384)
        pack["ids"] = ids
        pack["test"] = np.stack(
            [
                frozen_score(model, edit(x, ids, a * sigma, span), device, batch)
                for a, span in [(0, 1)] + GRID
            ]
        )
        wins += len(x) * (len(GRID) + 1)
        np.savez(dst / f"{k}.npz", **pack)
        print(
            "finished stratum",
            seed,
            k,
            wins,
            round(time.monotonic() - t0, 2),
            flush=True,
        )
    receipt = dict(
        seed=seed,
        checkpoint=SHA[seed],
        step=int(ck["step"]),
        original_bank=digest(old),
        max_archive_error=err,
        torch=torch.__version__,
        numpy=np.__version__,
        batch=batch,
        windows=wins,
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        seconds=time.monotonic() - t0,
        hashes=[digest(dst / f"{k}.npz") for k in range(6)],
    )
    (dst / "receipt.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SHA)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/weak_readout"))
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    infer(**vars(parser.parse_args()))
