"""Sealed-plan coverage and within-condition prediction errors, separate from learning."""

import json
import numpy as np
import pandas as pd
import torch
from .target_response import OUT, PARAMS, structure, prediction
from .target_response_run import normal_data, windows
from .joint_trajectory import SEEDS
from .protected_eval import parent
from .train import ROOT


@torch.no_grad()
def main():
    coverage = []
    predictions = []
    for inp in sorted((ROOT / "inputs").iterdir()):
        task = inp.name
        c = 3 if task == "SWAT" else 0
        cfg = json.loads((inp / "identity.json").read_text())
        origin = cfg["origin"]
        x = np.load(inp / "numeric.npy", mmap_mode="r")
        with np.load(inp / "plan.npz") as plan:
            u = np.unique(plan["u"])
        cumulative = np.r_[0, np.cumsum(x[:, c], dtype=np.float64)]

        def level(ends):
            return (cumulative[ends - origin + 1] - cumulative[ends - origin - 7]) / 8

        a, b = cfg["panels"]["query"]
        q = np.arange(a, b, 72)
        vals = level(u)
        ref = np.quantile(vals, [0, 0.05, 0.5, 0.95, 1])
        actual = level(q)
        coverage.append(
            dict(
                task=task,
                receiver=c,
                planned_unique=len(u),
                query_n=len(q),
                u_min=ref[0],
                u_p05=ref[1],
                u_median=ref[2],
                u_p95=ref[3],
                u_max=ref[4],
                query_median=np.median(actual),
                outside_all_planned_levels=np.mean(
                    (actual < ref[0]) | (actual > ref[-1])
                ),
            )
        )
        _, select = normal_data(task)
        ends = np.arange(71, len(select), 72)
        ends = ends[np.linspace(0, len(ends) - 1, min(1024, len(ends)), dtype=int)]
        select = torch.as_tensor(select, device="cuda", dtype=torch.float32)
        for seed in SEEDS:
            m, _ = parent("protected", seed, "source")
            j = json.loads(
                (OUT / "banks" / task / f"{seed}_source" / "receipt.json").read_text()
            )
            states = {
                k: torch.tensor(v, device="cuda") for k, v in j["weights"].items()
            }
            states["Z"] = torch.zeros(PARAMS, device="cuda")
            for i in range(0, len(ends), 128):
                block = windows(select, ends[i : i + 128])
                y = block[:, 64:].mT
                parts = structure(m, block)
                for mode, w in states.items():
                    base, mu = prediction(parts, y, w)
                    mse = (y - mu).square().mean()
                    self_mse = (y - base).square().mean()
                    predictions.append(
                        dict(
                            task=task,
                            seed=seed,
                            mode=mode,
                            windows=len(y),
                            self_MSE=float(self_mse),
                            conditional_MSE=float(mse),
                            peer_MSE_reduction=float(self_mse - mse),
                            response_RMS2=float((mu - base).square().mean()),
                        )
                    )
    pd.DataFrame(coverage).to_csv(OUT / "fit_coverage.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "normal_response.csv", index=False)


if __name__ == "__main__":
    main()
