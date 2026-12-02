"""Paired strict-propagation checks on archived development records."""

import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .evaluate import load
from .train import ROOT, W, digest, write
from .model import nll
from ..normal_agreement_probe import simulate


@torch.no_grad()
def run():
    tic = time.monotonic()
    path = W / "results/normal_agreement_v1/plan.json"
    plan = json.loads(path.read_text())["simulation"]
    rows = []
    for width, lag, scenario in plan:
        variants, _, _ = simulate(width, lag, scenario)
        names = list(variants)
        # All 32 prespecified edited interval endpoints, same aggregation in controls.
        windows = np.stack(
            [
                v[t - 71 : t + 1]
                for v in variants.values()
                for t in range(len(v) - 32, len(v))
            ]
        )
        x = torch.from_numpy(windows.astype("float32")).cuda()
        for seed in (2025, 2026, 2027):
            for arm in ("adaptive", "time", "fourier"):
                model, _ = load(arm, seed, "source", "fresh")
                stats, order = model(x)
                scores = (
                    nll(stats).amax(-1).reshape(len(names), 32).mean(-1).cpu().tolist()
                )
                for name, score in zip(names, scores, strict=True):
                    rows.append(
                        dict(
                            width=width,
                            lag=lag,
                            record=scenario,
                            seed=seed,
                            arm=arm,
                            edit=name,
                            score=score,
                        )
                    )
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / "probe_points.csv", index=False)
    comparisons = []
    for keys, df in tab.groupby(["arm", "seed", "width", "lag"]):
        piv = df.pivot(index="record", columns="edit", values="score")
        for pos, neg in [
            ("extra_delay", "clean"),
            ("extra_delay", "propagated"),
            ("weak", "clean"),
            ("weak", "weak_propagated"),
            ("self_lag", "clean"),
            ("self_lag", "self_input"),
        ]:
            a, b = piv[pos], piv[neg]
            auc = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
            comparisons.append(
                dict(
                    zip(("arm", "seed", "width", "lag"), keys),
                    positive=pos,
                    control=neg,
                    records=len(a),
                    AUC=auc,
                    paired_difference=(a - b).mean(),
                    paired_preference=((a > b) + 0.5 * (a == b)).mean(),
                )
            )
    pd.DataFrame(comparisons).to_csv(ROOT / "probe.csv", index=False)
    write(ROOT / "probe.json", dict(plan=digest(path), seconds=time.monotonic() - tic))


if __name__ == "__main__":
    run()
