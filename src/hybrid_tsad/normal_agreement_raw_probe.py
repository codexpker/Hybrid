"""Shared-observation control on the original sealed propagation and weak-edit records."""

from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from .normal_agreement import fields, endpoint, reference
from .normal_agreement_experiment import COMPARISONS, table
from .normal_agreement_probe import simulate
from .normal_agreement_target import OUT, OLD, read


def run(w):
    cfg = read(w / OUT / "full/raw.json")
    rows = []
    for c, lag, seed in read(w / OLD / "plan.json")["simulation"]:
        variants, _, _ = simulate(c, lag, seed)
        ref = reference(variants["clean"][:-100])
        for case, a in variants.items():
            x = a[-32:]
            h = np.arcsinh(ref.residual(a[-100:])[1][-32:] / ref.scale)
            feats = np.stack((np.arcsinh(x), np.log1p(x * x), h), -1)
            rows.append(
                dict(
                    width=c,
                    lag=lag,
                    seed=seed,
                    case=case,
                    score=endpoint(fields(feats, cfg)["joint"]),
                )
            )
    table(w / OUT / "raw_probe_points.csv", rows)
    stats = []
    for c in (25, 31):
        for lag in (1, 4, 8):
            subset = [r for r in rows if (r["width"], r["lag"]) == (c, lag)]
            for p, q in COMPARISONS:
                a, b = [
                    np.array([r["score"] for r in subset if r["case"] == k])
                    for k in (p, q)
                ]
                stats.append(
                    dict(
                        width=c,
                        lag=lag,
                        positive=p,
                        reference=q,
                        method="raw",
                        n=len(a),
                        AUC=roc_auc_score(np.repeat([1, 0], len(a)), np.r_[a, b]),
                        paired_mean=np.mean(a - b),
                        wins=int((a > b).sum()),
                        ties=int((a == b).sum()),
                    )
                )
    table(w / OUT / "raw_probe.csv", stats)


if __name__ == "__main__":
    run(Path.cwd())
