"""Post-run same-weight intervention. Clamp to the selected source-panel mean."""

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from .evaluate import load
from .measure import labels, volumes
from .model import nll
from .train import ROOT, digest, write


@torch.no_grad()
def run(seed):
    tic = time.monotonic()
    m, parent = load("adaptive", seed, "source", "fresh")
    receipt = json.loads(
        (ROOT / "models/source" / f"adaptive_{seed}_fresh" / "receipt.json").read_text()
    )
    center = next(
        order for step, _, order in receipt["curve"] if step == receipt["selected"]
    )
    rows = []
    for folder in sorted((ROOT / "inputs").iterdir()):
        task = folder.name
        spec = json.loads((folder / "identity.json").read_text())
        lo, hi = spec["panels"]["public"]
        x = torch.from_numpy(np.load(folder / "numeric.npy")).cuda()
        out = ROOT / "order_check" / str(seed) / task
        out.mkdir(parents=True, exist_ok=True)
        data = []
        for a in range(lo, hi, 256):
            idx = torch.arange(a, min(a + 256, hi), device="cuda") - spec["origin"]
            windows = x[idx[:, None] + torch.arange(-71, 1, device="cuda")]
            stats, _ = m(windows, order_override=center)
            data.append(nll(stats).amax(-1).cpu().numpy())
        s = np.concatenate(data)
        path = out / "source_mean.npy"
        np.save(path, s)
        bank = ROOT / "banks" / task / f"adaptive_{seed}_Z"
        reference = np.load(bank / "scores.npz")["Z"]
        scores = pd.read_csv(bank / "metrics.csv")
        ref = scores[(scores["mode"] == "Z") & (scores.panel == "public")].iloc[0]
        y = labels(task)[lo:hi]
        vpr, vroc = volumes(y, s)
        row = dict(
            task=task,
            seed=seed,
            start=lo,
            stop=hi,
            parent=parent,
            mean_order=center,
            source_mean_AP=average_precision_score(y, s),
            source_mean_ROC_AUC=roc_auc_score(y, s),
            source_mean_VUS_PR=vpr,
            source_mean_VUS_ROC=vroc,
            score_rho=spearmanr(reference, s).statistic,
            mean_abs_change=np.abs(reference - s).mean(),
            bank=digest(path),
        )
        for k in ("AP", "ROC_AUC", "VUS_PR", "VUS_ROC"):
            row["adaptive_minus_mean_" + k] = ref[k] - row["source_mean_" + k]
        rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT / f"order_check_{seed}.csv", index=False)
    write(ROOT / f"order_cost_{seed}.json", dict(seconds=time.monotonic() - tic))


if __name__ == "__main__":
    run(int(sys.argv[1]))
