"""Normal-only diagnostics, independent of target evaluation and source selection footprints."""

import json
import time
import numpy as np
import torch
import pandas as pd
from .operating_state import COHERENT_OUT, parent, SEEDS
from .revision_tail import groups
from .anchored_cross import normals
from .train import digest, write


def independent():
    rng = np.random.default_rng(88201)
    for domain, records in enumerate(groups("source")["select"]):
        used = [np.zeros(len(r), bool) for r in records]
        for _ in range(64):
            j = int(rng.integers(len(records)))
            i = int(rng.integers(len(records[j]) - 71))
            used[j][i : i + 72] = True
        for i, r in enumerate(records):
            starts = [
                s for s in range(0, len(r) - 71, 72) if not used[i][s : s + 72].any()
            ]
            if not starts:
                continue
            starts = np.asarray(starts)[
                np.linspace(0, len(starts) - 1, min(96, len(starts)), dtype=int)
            ]
            yield (
                f"source-{domain}-{i}",
                torch.as_tensor(
                    r[starts[:, None] + np.arange(72)],
                    device="cuda",
                    dtype=torch.float32,
                ),
                starts,
            )
    for task, x in normals():
        if not task.startswith("source"):
            yield task, x, None


@torch.no_grad()
def run():
    tic = time.monotonic()
    arms = (
        "coherent_full",
        "coherent_role_prec",
        "coherent_forced",
        "response_adaptive",
    )
    path = COHERENT_OUT / "normal_receivers.csv.gz"
    receipt = COHERENT_OUT / "normal_receipt.json"
    parents = {f"{arm}_{seed}": parent(arm, seed)[1] for seed in SEEDS for arm in arms}
    if receipt.exists() and path.exists():
        old = json.loads(receipt.read_text())
        if old["parents"] == parents and old["sha256"] == digest(path):
            return
    rows = []
    for seed in SEEDS:
        for arm in arms:
            m, _ = parent(arm, seed)
            for task, x, starts in independent():
                if arm.startswith("coherent"):
                    mu, p, lv, alpha, g = m.physical(x)
                    mass = alpha.sum(-1)
                else:
                    mu, p, order, f, c = m.distribution_block(x)
                    mass = f[5].any(-1).float()
                r = x[:, 64:].mT - mu
                q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0].clamp_min(0)
                top = torch.zeros_like(q, dtype=torch.bool).scatter_(
                    -1, q.topk(int(np.ceil(np.sqrt(q.shape[-1])))).indices, True
                )
                for j in range(q.shape[1]):
                    for label, ok in [
                        ("all", torch.ones_like(mass[:, j], dtype=torch.bool)),
                        ("low", mass[:, j] < 0.5),
                        ("high", mass[:, j] >= 0.5),
                    ]:
                        if not ok.any():
                            continue
                        vals = q[ok, j]
                        quant = torch.quantile(
                            vals, torch.tensor([0.5, 0.95, 0.99], device=x.device)
                        )
                        rows.append(
                            dict(
                                task=task,
                                seed=seed,
                                arm=arm,
                                column=j,
                                peer_mass=label,
                                n=len(vals),
                                first_start=int(starts[0])
                                if starts is not None
                                else None,
                                last_start=int(starts[-1])
                                if starts is not None
                                else None,
                                mse=float(r[ok, j].square().mean()),
                                mass=float(mass[ok, j].mean()),
                                q50=float(quant[0]),
                                q95=float(quant[1]),
                                q99=float(quant[2]),
                                top_rate=float(top[ok, j].float().mean()),
                            )
                        )
    pd.DataFrame(rows).to_csv(path, index=False)
    write(
        receipt,
        dict(parents=parents, sha256=digest(path), seconds=time.monotonic() - tic),
    )


if __name__ == "__main__":
    run()
