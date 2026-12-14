"""Pairing and deployability checks with published R3 score arrays."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import digest
from .guided_model import best, statistics
from .guided_predict import predict
from .guided_train import OUT
from .interval_relation import STRATA, batch, setup
from .interval_relation_bank import regression
from .model import LAGS, evaluation_masks


@torch.no_grad()
def main():
    setup(2025)
    root = Path("tmp/interval_relation16/out/scores")
    replay = []
    for base in root.iterdir():
        if not base.is_dir():
            continue
        current = OUT / "mechanism" / base.name.replace("trained", "B0")
        if not (current / "done.json").exists():
            continue
        old = np.concatenate(
            [
                np.load(base / f"{k}_scale.npz")["values"][0, :, :48].reshape(-1, 6)
                for k in range(6)
            ]
        ).astype(float)
        for k in range(6):
            data = base / f"{k}_test.npz"
            assert (
                digest(data)
                == json.loads((base / f"{k}.json").read_text())["hashes"]["test"]
            )
            raw = np.load(data)
            new = np.load(current / f"{k}.npz")
            assert np.array_equal(new["test_order"][:, [0, 4]], raw["ids"])
            take = [
                raw["cases"].tolist().index(c)
                for c in [[0.0, 1], [0.35, 8], [-0.35, 8]]
            ]
            sums = raw["values"][take, :, :48].reshape(3, -1, 8, 6)
            original = np.abs((sums - old.mean(0)) / old.std(0, ddof=1)).max(-1)
            delta = abs(new["test"][:, :, 2] - original)
            replay.append(
                dict(base=base.name, k=k, mean=delta.mean(), maximum=delta.max())
            )
            assert delta.max() < 0.001
    pd.DataFrame(replay).to_csv(OUT / "replay.csv", index=False)
    rows = []
    masks = evaluation_masks(8, "cuda").repeat_interleave(16, -1)
    for k, (lag, sigma) in enumerate(STRATA):
        x, p = batch(65000000 + k * 100000, 1024, k)
        if k == 0:
            for arm in ("B1", "B2"):
                folder = OUT / "mechanism" / (arm + "2025")
                a = predict(
                    x[:12],
                    OUT / "syn" / arm / "2025" / "selected.pt",
                    folder / "calibration.pt",
                    "cuda",
                )
                np.testing.assert_allclose(
                    a["channels"],
                    np.load(folder / "0.npz")["confirm"][0, :12],
                    rtol=2e-4,
                    atol=2e-5,
                )
        x = torch.tensor(x, device="cuda", dtype=torch.float32).mT
        p = torch.tensor(p, device="cuda")
        i = torch.arange(len(x), device="cuda")
        f, d = p[:, 4], p[:, 0]
        v = (masks[:, f, -1] != masks[:, d, -1 - lag]).T
        for method in ["simple", "prefix"]:
            if method == "simple":
                ix, ok = regression(x, masks)[1:3]
                at = ix[i, :, f, -1]
                sender, offset = at % 8, at // 8
                active = ok[i, :, f, -1]
            else:
                valid = masks[None] != masks[:, f, -1].T[:, :, None, None]
                # Select the hidden receiver's view. A time is visible iff its mask bit differs.
                index = (
                    torch.arange(192, device="cuda")[None, :]
                    - torch.tensor(LAGS, device="cuda")[:, None]
                )
                stat = statistics(
                    (x[:, None] * valid).flatten(0, 1), valid.flatten(0, 1), index
                )
                z, j = best(stat)[:2]
                a = j.reshape(-1, 5, 8)[i, :, f]
                sender, offset = a // 7, a % 7
                active = z.reshape(-1, 5, 8)[i, :, f] >= 4
            s = (sender == d[:, None]) & active
            lag_match = (offset == LAGS.index(lag)) & active
            rows.append(
                dict(
                    method=method,
                    lag=lag,
                    noise=sigma,
                    n=int(v.sum()),
                    sender=float(s[v].float().mean()),
                    delay=float(lag_match[v].float().mean()),
                    pair=float((s & lag_match)[v].float().mean()),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "identification.csv", index=False)


if __name__ == "__main__":
    main()
