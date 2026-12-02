"""Label-side analysis on archived public and QUERY indices."""

import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from .revision import OUT
from .train import digest
from .measure import labels, volumes
from ..left_smd_reliability_eval import independent_check


def measure(path):
    if (path.parent / "metrics.csv").exists():
        return
    cfg = json.loads(path.read_text())
    assert digest(path.parent / "scores.npz") == cfg["bank"]
    lab = labels(cfg["task"])
    rows = []
    with np.load(path.parent / "scores.npz") as z:
        for k in z.files:
            name, panel = k.rsplit("_", 1)
            a, b = cfg["input"]["panels"][panel]
            y = lab[a:b]
            s = z[k]
            assert len(y) == len(s) == b - a
            ap, roc = average_precision_score(y, s), roc_auc_score(y, s)
            err = np.max(np.abs(np.asarray(independent_check(y, s)) - [ap, roc]))
            assert err < 1e-10
            pr, vr = volumes(y, s)
            rows.append(
                dict(
                    task=cfg["task"],
                    variant=cfg["variant"],
                    seed=cfg["seed"],
                    name=name,
                    panel=panel,
                    start=a,
                    stop=b,
                    positives=int(y.sum()),
                    AP=ap,
                    ROC_AUC=roc,
                    VUS_PR=pr,
                    VUS_ROC=vr,
                    check=err,
                    bank=cfg["bank"],
                    parent=cfg["parent"],
                )
            )
    pd.DataFrame(rows).to_csv(path.parent / "metrics.csv", index=False)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(measure, sorted((OUT / "banks").glob("*/*/receipt.json"))))
