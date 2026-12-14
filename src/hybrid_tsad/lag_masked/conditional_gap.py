"""Frozen conditional-gap diagnostic. Inference only. Positions indexed by hidden view."""

import argparse
from pathlib import Path
import json
import time
import numpy as np

if __package__:
    from .weak_readout import SHA, STRATA, digest, edit
else:
    from weak_readout import SHA, STRATA, digest, edit

ROLES = ("fit", "clean", "weak")
DOC = Path("docs/experiments/lag_masked/range_restoration")


def inputs(k, role):
    lag, sigma = STRATA[k]
    fit = role == "fit"
    start = (31000000 if fit else 41000000) + 10000 * k
    count = 2048 if fit else 1024
    x, orders = [], []
    for i in range(start, start + count):
        rng = np.random.default_rng(i)
        d = rng.normal(size=(384, 4))
        f = 0.8 * np.roll(d, lag, axis=0) + rng.normal(size=(384, 4)) * sigma
        p = rng.permutation(8)
        x.append(np.column_stack([d, f])[-192:, p])
        orders.append(p.argsort())
    order = np.stack(orders)
    x = edit(np.stack(x), order[:, [0, 4]], 0.35 * sigma if role == "weak" else 0, 8)
    return x, order


def infer(seed, root, prev, out, device):
    import torch
    from torch.nn import functional as F
    from hybrid_tsad.lag_masked.model import MaskedDetector, evaluation_masks

    torch.set_num_threads(1)
    model = MaskedDetector("full", restore_range=True)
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
    model.load_state_dict(ck["model"], strict=True)
    model.eval().requires_grad_(False).to(device)
    dst = out / str(seed)
    dst.mkdir(parents=True, exist_ok=True)
    masks = evaluation_masks(8, device)
    np.save(dst / "masks.npy", masks.cpu().numpy())
    t = time.monotonic()
    bank = prev / str(seed)
    receipt = json.loads((bank / "receipt.json").read_text())
    errors = []
    assert receipt["checkpoint"] == SHA[seed]
    with torch.inference_mode():
        for k in range(6):
            archive = bank / f"{k}.npz"
            assert digest(archive) == receipt["hashes"][k]
            with np.load(archive) as old:
                for role in ROLES:
                    x, order = inputs(k, role)
                    assert np.array_equal(
                        order[:, [0, 4]], old["fit_ids" if role == "fit" else "ids"]
                    )
                    ref = (
                        old["fit"]
                        if role == "fit"
                        else old["test"][0 if role == "clean" else 16]
                    )
                    all_batches = []
                    for batch in torch.as_tensor(x, device=device).split(128):
                        group = []
                        for mask in masks:
                            y = model(
                                batch, mask[None].expand(len(batch), -1, -1), loss=False
                            )
                            pred = y["reconstruction"]
                            z = batch.transpose(1, 2).unflatten(-1, (12, 16))
                            cos = 1 - F.cosine_similarity(
                                model.encoder.patch_embedding(z),
                                model.encoder.patch_embedding(pred),
                                dim=-1,
                                eps=1e-8,
                            )
                            assert torch.equal(
                                (z - pred).abs() + cos[..., None], y["local"]
                            )
                            fields = torch.cat(
                                [pred.flatten(-2), cos, y["local"][:, :, -1, -1, None]],
                                -1,
                            )
                            group.append(fields)
                        pred = torch.stack(group, 1)
                        off = pred[:, :, :, 204].mean(-1).mean(1)
                        all_batches.append((pred.cpu().numpy(), off.cpu().numpy()))
                    arr = np.concatenate([a for a, _ in all_batches])
                    off = np.concatenate([b for _, b in all_batches])
                    assert np.isfinite(arr).all()
                    local = arr[..., 204].mean(1)
                    errors.append(
                        float(
                            max(
                                abs(off - ref[:, 32]).max(),
                                abs(local - ref[:, :32:4]).max(),
                            )
                        )
                    )
                    assert errors[-1] < 2e-6
                    np.savez(
                        dst / f"{k}_{role}.npz",
                        pred=arr[..., :192],
                        cos=arr[..., 192:204],
                        local=arr[..., 204],
                        official=off,
                    )
            print(seed, k, max(errors), time.monotonic() - t, flush=True)
    files = sorted([*dst.glob("*.npz"), dst / "masks.npy"])
    assert len(files) == 19
    data = dict(
        seed=seed,
        checkpoint=digest(path),
        step=ck["step"],
        seconds=time.monotonic() - t,
        torch=torch.__version__,
        numpy=np.__version__,
        max_error=max(errors),
        hashes={p.name: digest(p) for p in files},
    )
    (dst / "receipt.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=SHA)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("records"))
    p.add_argument("--prev", type=Path, default=Path("results/weak_readout"))
    p.add_argument("--device", default="cuda")
    infer(**vars(p.parse_args()))
