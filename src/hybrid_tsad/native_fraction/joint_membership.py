"""Interpret the fixed background on planned update windows and sealed QUERY scores."""

import json
import math
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from .joint_trajectory import OUT, SEEDS, EPS, score
from .joint_eval import parent
from .train import ROOT
from .measure import labels


@torch.no_grad()
def main():
    rows = []
    for task in sorted((ROOT / "inputs").iterdir()):
        meta = json.loads((task / "identity.json").read_text())
        plan = np.load(task / "plan.npz")
        x = np.load(task / "numeric.npy", mmap_mode="r")
        c = x.shape[-1]
        sel = np.unique(plan["u"].flatten())
        sel = sel[np.linspace(0, len(sel) - 1, min(256, len(sel)), dtype=int)]
        for seed in SEEDS:
            m, _ = parent("full", seed, "source")
            w = torch.tensor(
                x[(sel - meta["origin"])[:, None] + np.arange(-71, 1)], device="cuda"
            )
            sc = score(m.features(w)).cpu().numpy()
            ss = {"planned_U_sample": sc}
            bank = OUT / "banks" / task.name / f"full_{seed}_source"
            with np.load(bank / "scores.npz") as data:
                q = data["Z_query"]
                lo, hi = meta["panels"]["query"]
                lab = labels(task.name)[lo:hi].astype(bool)
                for label, mask in [("QUERY_normal", ~lab), ("QUERY_event", lab)]:
                    ss[label] = q[mask]
            for split, s in ss.items():
                odds = s.astype(float) * 8 * c + math.log(EPS / (1 - EPS))
                r = expit(-odds)
                rows.append(
                    dict(
                        task=task.name,
                        seed=seed,
                        split=split,
                        n=len(s),
                        score_median=np.median(s),
                        score_p95=np.quantile(s, 0.95),
                        mean_normal_responsibility=r.mean(),
                        fraction_normal_responsibility_over_99=np.mean(r > 0.99),
                        fraction_below_01=np.mean(r < 0.01),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "membership.csv", index=False)


if __name__ == "__main__":
    main()
