"""Post-run score decomposition. No endpoint or score is selected here."""

import json
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from .train import ROOT, write
from .evaluate import load
from .model import nll
from .measure import volumes, author, labels


@torch.no_grad()
def run():
    tic = time.monotonic()
    model, _ = load("adaptive", 2025, "source", "fresh")
    out = []
    for task in [
        "PSM",
        "SWAT",
        *sorted(p.name for p in (ROOT / "inputs").glob("machine-*")),
    ]:
        folder = ROOT / "inputs" / task
        meta = json.loads((folder / "identity.json").read_text())
        lo, hi = meta["panels"]["public"]
        ids = np.arange(lo, hi, 97)
        x = torch.from_numpy(np.load(folder / "numeric.npy")).cuda()
        rows = []
        for batch in np.array_split(ids, max(1, int(np.ceil(len(ids) / 256)))):
            w = x[
                torch.tensor(batch - meta["origin"], device="cuda")[:, None]
                + torch.arange(-71, 1, device="cuda")
            ]
            st, order = model(w)
            ll = nll(st)
            score, c = ll.max(-1)
            feat = st[torch.arange(len(st), device="cuda"), c]
            rows.append(
                torch.stack(
                    (
                        score,
                        c,
                        feat[:, 0] / 16,
                        feat[:, 4] - feat[:, 3] / 16,
                        order.flatten(),
                    ),
                    -1,
                )
                .cpu()
                .numpy()
            )
        score, c, energy, volume, a = np.concatenate(rows).T
        archived = np.load(ROOT / "banks" / task / "adaptive_2025_Z/scores.npz")["Z"][
            ids - lo
        ]
        np.testing.assert_allclose(score, archived, rtol=2e-4, atol=5e-5)
        y = labels(task)[ids]
        for label in (0, 1):
            take = y == label
            if not take.any():
                continue
            count = np.bincount(c[take].astype(int))
            out.append(
                dict(
                    task=task,
                    system_label=label,
                    points=take.sum(),
                    mean_order=a[take].mean(),
                    order_sd=a[take].std(),
                    median_score=np.median(score[take]),
                    median_energy=np.median(energy[take]),
                    median_volume=np.median(volume[take]),
                    top_receiver=int(count.argmax()),
                    top_share=count.max() / count.sum(),
                    rho_score_energy=spearmanr(score[take], energy[take]).statistic
                    if take.sum() > 2
                    else None,
                )
            )
    pd.DataFrame(out).to_csv(ROOT / "decomposition.csv", index=False)
    # Independent published implementation on an entire real entity and tied-score synthetic test.
    task = "machine-1-1"
    f = ROOT / "banks" / task / "adaptive_2025_Z"
    lo, hi = json.loads((f / "bank.json").read_text())["panels"]["public"]
    v = np.load(f / "scores.npz")["Z"]
    y = labels(task)[lo:hi]
    res = author().RangeAUC_volume_opt(y, v, 100, 250)
    delta = np.max(np.abs(np.asarray(volumes(y, v)) - [res[-1], res[-2]]))
    assert delta < 1e-9
    write(
        ROOT / "real_metric_check.json",
        dict(
            task=task,
            points=len(y),
            VUS_max_error=delta,
            seconds=time.monotonic() - tic,
        ),
    )


if __name__ == "__main__":
    run()
