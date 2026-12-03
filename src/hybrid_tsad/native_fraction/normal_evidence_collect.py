"""Consume sealed banks on their original axes. GPU-side learners do not import labels."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from .evidence_parts import OUT
from .revision_metrics import measure
from .train import digest


def main():
    completed = set()
    with ProcessPoolExecutor(8) as pool:
        while len(completed) < 216:
            paths = {
                p
                for kind in ("components", "banks")
                for p in (OUT / kind).glob("*/*/receipt.json")
            }
            ready = sorted(
                p for p in paths - completed if time.time() - p.stat().st_mtime > 1
            )
            if not ready:
                time.sleep(3)
                continue
            list(pool.map(measure, ready))
            completed.update(ready)
    frames = []
    audits = []
    jobs = []
    weights = []
    for p in sorted(completed):
        j = json.loads(p.read_text())
        assert digest(p.with_name("scores.npz")) == j["bank"]
        frames.append(
            pd.read_csv(p.with_name("metrics.csv")).assign(init=j.get("init", "source"))
        )
        if "seconds" in j:
            jobs.append(
                {
                    k: j[k]
                    for k in (
                        "task",
                        "seed",
                        "init",
                        "parent",
                        "bank",
                        "seconds",
                        "prepare_and_update_seconds",
                        "source_q90",
                        "source_mad",
                    )
                }
            )
            for mode, w in j["weights"].items():
                weights.append(
                    dict(
                        task=j["task"],
                        seed=j["seed"],
                        init=j["init"],
                        mode=mode,
                        updates=j["steps"][mode],
                        scale0=w[0],
                        scale1=w[1],
                        prior_shift=w[2],
                    )
                )
        a = p.with_name("target_gradients.csv")
        if a.exists():
            audits.append(pd.read_csv(a).assign(task=j["task"], seed=j["seed"]))
    assert len(jobs) == 126 and len(audits) == 90
    for name, df in (
        ("entity", pd.concat(frames)),
        ("target_gradients", pd.concat(audits)),
        ("cost", pd.DataFrame(jobs)),
        ("endpoints", pd.DataFrame(weights)),
    ):
        df.to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
