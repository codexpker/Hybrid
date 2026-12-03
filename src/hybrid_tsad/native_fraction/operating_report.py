"""Sealed score/label comparison and input, support and state-update receipts."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .operating_state import OUT
from .revision_metrics import measure
from .train import digest, write


def main(follow, out=OUT, expected=396):
    tic = time.monotonic()
    with ProcessPoolExecutor(10) as pool:
        while True:
            paths = sorted((out / "banks").glob("*/*/receipt.json"))
            if not follow and len(paths) != expected:
                raise RuntimeError(f"Expected {expected} receipts; found {len(paths)}")
            ready = [
                p
                for p in paths
                if time.time() - p.stat().st_mtime > 1
                and not p.with_name("metrics.csv").exists()
            ]
            if ready:
                list(pool.map(measure, ready))
            if len(paths) == expected and all(
                p.with_name("metrics.csv").exists() for p in paths
            ):
                break
            time.sleep(3)
    rows = []
    jobs = []
    updates = []
    normal = []
    for p in paths:
        j = json.loads(p.read_text())
        assert digest(p.with_name("scores.npz")) == j["bank"]
        df = pd.read_csv(
            p.with_name("metrics.csv"),
            engine="python",
            dtype={"bank": str, "parent": str},
        )
        assert (df.bank == j["bank"]).all()
        df["init"] = j["init"]
        rows.append(df)
        key = {k: j[k] for k in ["task", "seed", "variant", "init"]}
        jobs.append(
            key
            | {
                k: j[k]
                for k in [
                    "parent",
                    "bank",
                    "seconds",
                    "scale",
                    "prepare_and_update_seconds",
                ]
            }
            | {"plan": j["input"]["plan"], "input": j["input"]["numeric"]}
        )
        for name, w in j["weights"].items():
            updates.append(
                key
                | dict(
                    mode=name,
                    steps=j["steps"][name],
                    state_delta=np.linalg.norm(w[:20]),
                    response_delta=np.linalg.norm(w[20:]),
                )
            )
        for name, diag in j["normal"].items():
            normal.append(key | {"mode": name} | diag)
    df = pd.concat(rows, ignore_index=True)
    assert not df.duplicated(["task", "seed", "name", "panel", "variant", "init"]).any()
    df.to_csv(out / "entity.csv", index=False)
    pd.DataFrame(jobs).to_csv(out / "banks.csv", index=False)
    pd.DataFrame(updates).to_csv(out / "updates.csv", index=False)
    pd.DataFrame(normal).to_csv(out / "normal.csv", index=False)
    sources = [
        json.loads(p.read_text())
        for p in sorted((out / "models").glob("*/receipt.json"))
    ]
    write(out / "sources.json", sources)
    checks = [
        json.loads(p.read_text()) for p in sorted((out / "checks").glob("*_0.json"))
    ]
    write(out / "checks.json", checks)
    write(
        out / "cost.json",
        dict(
            source_seconds=sum(s["seconds"] for s in sources),
            summed_target_job_seconds=sum(j["seconds"] for j in jobs),
            metrics_wait_and_compute_seconds=time.monotonic() - tic,
            max_rank_check=float(df.check.max()),
        ),
    )


if __name__ == "__main__":
    main("--follow" in sys.argv)
