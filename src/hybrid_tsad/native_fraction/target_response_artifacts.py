"""Publish derived summaries; retain numerical traces, support data and banks on the author host."""

import json
import pandas as pd
import numpy as np
from .normal_evidence import OUT as OLD
from .target_response import OUT
from .train import digest


def main():
    ctx = sorted((OUT / "context").glob("*/summary.csv"))
    assert len(ctx) == 30
    pd.concat([pd.read_csv(p) for p in ctx], ignore_index=True).to_csv(
        OUT / "context_summary.csv.gz", index=False
    )
    traces = pd.concat([pd.read_csv(p.with_name("trace.csv")) for p in ctx])
    values = [
        "level",
        "Z",
        "U",
        "replay",
        "N",
        "probe_permitted_peers",
        "probe_role_state",
        "distance_permitted_peers",
    ]
    traces["offset_bin"] = traces.offset // 8 * 8
    traces.groupby(["task", "receiver", "seed", "offset_bin"])[values].mean().to_csv(
        OUT / "transition_curves.csv.gz"
    )
    ids = []
    replay_checks = []
    paths = sorted((OUT / "banks").glob("*/*/receipt.json"))
    assert len(paths) == 126
    for p in paths:
        j = json.loads(p.read_text())
        if j["init"] == "source":
            archive = (
                OLD
                / "banks"
                / j["task"]
                / f"normal_{j['seed']}_source"
                / "target_gradients.csv"
            )
            logged = pd.read_csv(archive).query("mode=='U'").sort_values("step")
            with np.load(p.with_name("legacy_influence.npz")) as f:
                ix = logged.step.to_numpy() - 1
                grad = f["grad"][ix]
                wt = f["weight"][ix]
                dyn = {
                    "weight_mean": wt.mean(1),
                    "weighted_gradient_norm": np.linalg.norm(
                        (grad * wt[..., None]).mean(1), axis=1
                    ),
                }
                for metric, actual in dyn.items():
                    expected = logged[metric].to_numpy()
                    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-5)
                    replay_checks.append(
                        dict(
                            task=j["task"],
                            seed=j["seed"],
                            metric=metric,
                            steps=len(ix),
                            max_error=np.max(np.abs(actual - expected)),
                        )
                    )
        ids.append(
            dict(
                task=j["task"],
                seed=j["seed"],
                init=j["init"],
                parent=j["parent"],
                plan=j["input"]["plan"],
                inputs=j["input"]["numeric"],
                receipt=digest(p),
                scores=j["bank"],
                legacy_trace=digest(p.with_name("legacy_influence.npz"))
                if j["init"] == "source"
                else None,
                expanded_trace=digest(p.with_name("expanded_influence.npz"))
                if j["init"] == "source"
                else None,
            )
        )
    pd.DataFrame(replay_checks).to_csv(OUT / "legacy_replay_checks.csv", index=False)
    pd.DataFrame(ids).to_csv(OUT / "asset_identity.csv", index=False)


if __name__ == "__main__":
    main()
