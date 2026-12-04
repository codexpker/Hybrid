"""Validate the information used by the diagnostic normal equation and bind model assets."""

import hashlib
import json
import sys
import numpy as np
import pandas as pd
import torch
from .structure_chain import OUT, ideal_law, records
from .structured_fit import parent, source_flat, regime, SEEDS
from .peer_state_probe import scores as parent_scores
from .peer_state import features, COUNT
from .train import digest
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def verify():
    rows = []
    fresh = []
    for bank, start in (
        ("archived", 680001),
        ("resampled", 848021),
        ("fresh_1204064", 1204064),
    ):
        for lag in (4, 8, 16):
            for noise in (0.04, 0.4):
                for view in ("clean", "weak", "propagated", "delay"):
                    x, ids = records(start, 96, lag, noise, view)
                    e, p, _, ix, g, edge_lag = ideal_law(x)
                    followers = ids[:, 4:]
                    drivers = ids[:, :4]
                    correct = (
                        (ix.gather(1, followers) == drivers)
                        & (edge_lag.gather(1, followers) == lag)
                        & (g.gather(1, followers) > 0)
                    )
                    actual = p[..., 0, 0, 0].gather(1, followers)
                    rows.append(
                        dict(
                            bank=bank,
                            lag=lag,
                            noise=noise,
                            view=view,
                            records=len(x),
                            edges=correct.numel(),
                            correct_edges=int(correct.sum()),
                            correct_nulls=int((g.gather(1, drivers) == 0).sum()),
                            correct_scales=int(
                                torch.isclose(
                                    actual, actual.new_tensor(noise**-2)
                                ).sum()
                            ),
                        )
                    )
    for seed in SEEDS:
        net, _ = parent("protected", seed, "source")
        flat = source_flat("peer", seed, "source")
        plat, pr = regime(1240192, 96)
        for lag, noise, end, platform in [
            (lag, n, 191, False) for lag in (4, 8, 16) for n in (0.04, 0.4)
        ] + [(8, 0.1, i, True) for i in (120, 191)]:
            vals = {}
            for v in (
                ("clean", "propagated", "violation")
                if platform
                else ("clean", "propagated", "delay", "weak")
            ):
                if platform:
                    x, rc = plat[v][:, end - 71 : end + 1], pr
                else:
                    x, ids = records(1204064, 96, lag, noise, v)
                    rc = ids[:, 4]
                f, raw = features(net, x, True)
                s = parent_scores(f, raw, rc, flat, x.new_zeros(10 + COUNT), "peer")
                vals[v] = s.cpu().numpy()
            for pos, neg in (
                (("violation", "propagated"), ("propagated", "clean"))
                if platform
                else (("weak", "clean"), ("delay", "propagated"))
            ):
                a = vals[pos]
                b = vals[neg]
                for j, key in enumerate(("local_conditional_nll", "system_nll")):
                    fresh.append(
                        dict(
                            bank="fresh_1204064",
                            seed=seed,
                            end=end,
                            lag=lag,
                            noise=noise,
                            stat=key,
                            contrast=pos + "-" + neg,
                            auc=roc_auc_score(
                                np.r_[np.ones(len(a)), np.zeros(len(b))],
                                np.r_[a[:, j], b[:, j]],
                            ),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "oracle_identity.csv", index=False)
    pd.DataFrame(fresh).to_csv(OUT / "fresh_parent.csv", index=False)


def assets():
    rows = []
    for p in sorted((OUT / "banks").glob("*/*/receipt.json")):
        j = json.loads(p.read_text())
        seed = j["seed"]
        init = j["init"]
        prev = OUT.parent / "protected_peer_state" / "models" / f"peer_{seed}"
        for name, w in j["weights"].items():
            rows.append(
                dict(
                    task=j["task"],
                    seed=seed,
                    init=init,
                    mode=name,
                    parent=j["parent"],
                    peer_weight=digest(
                        prev / ("selected.pt" if init == "source" else "initial.pt")
                    ),
                    source_weight=j["source_sha"],
                    target_vector=hashlib.sha256(
                        np.array(w, dtype="<f4").tobytes()
                    ).hexdigest(),
                    input=j["input"]["numeric"],
                    plan=j["input"]["plan"],
                    bank=j["bank"],
                    receipt=digest(p),
                )
            )
    assert len(list((OUT / "banks").glob("*/*/receipt.json"))) == 126
    pd.DataFrame(rows).to_csv(OUT / "assets.csv", index=False)
    fresh = list((OUT / "models").glob("*/fresh.csv"))
    assert len(fresh) == 12
    pd.concat([pd.read_csv(p) for p in fresh]).to_csv(OUT / "fresh.csv", index=False)


if __name__ == "__main__":
    (assets if sys.argv[1] == "assets" else verify)()
