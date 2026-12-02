"""Measure source drift and single-event margins using sealed endpoint maps and training roles."""

import json
from pathlib import Path
import numpy as np
from hybrid_tsad.local_evidence_target import roles
from hybrid_tsad.normal_agreement_score import training_keys
from hybrid_tsad.normal_agreement_target import OUT
from hybrid_tsad.normal_agreement_experiment import table
from hybrid_tsad.timeradar_history_deviation_eval import position


def read(path):
    return json.loads(path.read_text())


def score(gram, theta, var):
    v = np.r_[-theta, 1.0]
    return np.einsum("i,ncij,j->nc", v, gram, v).clip(min=0).max(1) / var


def run(w):
    root = w / OUT
    rows = []
    for path in sorted((root / "targets").glob("*/full")):
        task = path.parent.name
        if not (path / "F.json").is_file():
            continue
        _, _, _, _, u, f = roles(w, task)
        for state in ("full", "initial"):
            dest = path.parent / state
            keys = training_keys(state, u, f)
            support = np.unique(np.r_[f["positive"].ravel(), f["negative"].ravel()])
            official = read(root / state / "condition.json")
            var = official["variance"]
            gram = np.load(dest / "train.npy", mmap_mode="r")[position(keys, support)]
            ip = position(support, f["positive"])
            iq = position(support, f["negative"])
            wt = np.broadcast_to(f["weights"], ip.shape)
            with np.load(root / state / "replay.npz") as r:
                mu = r["gram"][r["plan"][:240]].mean((0, 1))
            original = np.r_[0.0, official["beta"]]
            modes = ("Z", "normal", "F") if state == "full" else ("Z", "F")
            z = score(gram, original, var)
            for mode in modes:
                theta = (
                    original
                    if mode == "Z"
                    else np.array(read(dest / (mode + ".json"))["theta"])
                )
                s = score(gram, theta, var)
                pos = s[ip]
                neg = s[iq]
                delta = theta - original
                rows.append(
                    dict(
                        task=task,
                        initialization=state,
                        mode=mode,
                        events=1,
                        pair_presentations=ip.size,
                        positive_endpoints=len(np.unique(ip)),
                        negative_endpoints=len(np.unique(iq)),
                        mean_score_gap=np.average(pos - neg, weights=wt),
                        pair_win_rate=np.average(pos > neg, weights=wt),
                        normal_support_mean_change=np.mean((s - z)[np.unique(iq)]),
                        source_prediction_drift=float(delta @ mu @ delta / var),
                    )
                )
    table(root / "support_diagnostics.csv", rows)


if __name__ == "__main__":
    run(Path.cwd())
