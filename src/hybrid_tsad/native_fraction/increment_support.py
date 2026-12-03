"""Sample-level support fit and retrospective ordering diagnosis of SMD normal continuation."""

import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from .operating_state import SEEDS, parent, output_root
from .operating_adapt import score
from .anchored_cross import normals
from .measure import labels
from .train import ROOT
from .increment_risk import OUT


@torch.no_grad()
def run(arm):
    normal = {name: x for name, x in normals() if name.startswith("machine-")}
    summary = []
    ranks = []
    for inp in sorted((ROOT / "inputs").glob("machine-*")):
        ident = json.loads((inp / "identity.json").read_text())
        if not ident["eligible"]:
            continue
        data = np.load(inp / "numeric.npy", mmap_mode="r")
        with np.load(inp / "plan.npz") as plan:
            ends = np.unique(plan["copy"])
        ends = ends[np.linspace(0, len(ends) - 1, min(len(ends), 96), dtype=int)]
        support = torch.tensor(
            data[ends[:, None] - ident["origin"] + np.arange(-71, 1)], device="cuda"
        )
        lo, hi = ident["panels"]["query"]
        y = np.asarray(labels(inp.name)[lo:hi], dtype=bool)
        for seed in SEEDS:
            root = output_root(arm) / "banks" / inp.name / f"{arm}_{seed}_source"
            receipt = json.loads((root / "receipt.json").read_text())
            m, sha = parent(arm, seed)
            assert sha == receipt["parent"]
            with np.load(root / "scores.npz") as bank:
                z = bank["Z_query"]
                for mode in ("Z", "normal_support", "F"):
                    a = bank[mode + "_query"]
                    pct = rankdata(a) / len(a)
                    ranks.append(
                        dict(
                            arm=arm,
                            seed=seed,
                            task=inp.name,
                            mode=mode,
                            positives=int(y.sum()),
                            negatives=int((~y).sum()),
                            positive_score=float(a[y].mean()),
                            negative_score=float(a[~y].mean()),
                            positive_change=float((a[y] - z[y]).mean()),
                            negative_change=float((a[~y] - z[~y]).mean()),
                            positive_rank=float(pct[y].mean()),
                            top_one_percent_recall=float((pct[y] > 0.99).mean()),
                            ap=average_precision_score(y, a),
                            roc=roc_auc_score(y, a),
                        )
                    )
            for panel, x in (
                ("normal_support", support),
                ("normal_select", normal[inp.name]),
            ):
                zmu, zp, zlevel, *_ = m.physical(x)
                for mode in ("Z", "normal_support", "F"):
                    w = (
                        None
                        if mode == "Z"
                        else torch.tensor(receipt["weights"][mode], device=x.device)
                    )
                    mu, p, level, a, g = m.physical(x, w)
                    r = x[:, 64:].mT - mu
                    q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0]
                    ld = torch.linalg.slogdet(p).logabsdet
                    summary.append(
                        dict(
                            arm=arm,
                            seed=seed,
                            task=inp.name,
                            panel=panel,
                            mode=mode,
                            n=len(x),
                            mse=float(r.square().mean()),
                            level_mae=float(r.mean(-1).abs().mean()),
                            nll=float(((q - ld) / 16).mean()),
                            logdet=float(ld.mean()),
                            score=float(score(q, receipt["scale"]).mean()),
                            mean_change=float((mu - zmu).abs().mean()),
                            state_change=float((level - zlevel).abs().mean()),
                            precision_logdet_change=float(
                                (ld - torch.linalg.slogdet(zp).logabsdet).abs().mean()
                            ),
                            peer_mass=float(a.sum(-1).mean()),
                        )
                    )
    pd.DataFrame(summary).to_csv(OUT / (arm + "_support.csv"), index=False)
    pd.DataFrame(ranks).to_csv(OUT / (arm + "_rank.csv"), index=False)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
