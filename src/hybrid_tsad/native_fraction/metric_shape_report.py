"""Evaluate sealed banks and consolidate full-precision results."""

import sys
import json
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from .metric_shape import OUT, fit_path
from .revision_metrics import measure
from .train import write, digest


def main():
    tic = time.monotonic()
    with ProcessPoolExecutor(10) as pool:
        while True:
            paths = sorted((OUT / "banks").glob("*/*/receipt.json"))
            if len(paths) != 126 and "--follow" not in sys.argv:
                raise RuntimeError(f"Found {len(paths)} of 126 sealed banks")
            ready = [
                p
                for p in paths
                if time.time() - p.stat().st_mtime > 1
                and not p.with_name("metrics.csv").exists()
            ]
            if ready:
                list(pool.map(measure, ready))
            if len(paths) == 126 and all(
                p.with_name("metrics.csv").exists() for p in paths
            ):
                break
            time.sleep(3)
    rows = []
    jobs = []
    updates = []
    for path in paths:
        receipt = json.loads(path.read_text())
        arm, seed = receipt["variant"], receipt["seed"]
        assert receipt["parent"] == digest(fit_path(seed, arm))
        assert digest(path.with_name("scores.npz")) == receipt["bank"]
        f = pd.read_csv(path.with_name("metrics.csv"))
        assert (f.bank == receipt["bank"]).all()
        rows.append(f)
        jobs.append(
            {
                k: receipt[k]
                for k in [
                    "task",
                    "variant",
                    "seed",
                    "parent",
                    "bank",
                    "seconds",
                    "prepare_seconds",
                    "update_seconds",
                ]
            }
            | {"plan": receipt["input"]["plan"], "input": receipt["input"]["numeric"]}
        )
        for k, n in receipt["steps"].items():
            updates.append(
                dict(
                    task=receipt["task"],
                    seed=seed,
                    init=arm,
                    mode=k,
                    steps=n,
                    delta=receipt["displacements"][k],
                )
            )
    df = pd.concat(rows, ignore_index=True)
    assert not df.duplicated(["seed", "task", "name", "panel"]).any()
    for (name, seed), g in df.groupby(["name", "seed"]):
        assert len(g) == (12 if name in ["F", "random_F", "normal_support"] else 30)
    df.to_csv(OUT / "entity.csv", index=False)
    pd.DataFrame(jobs).to_csv(OUT / "banks.csv", index=False)
    pd.DataFrame(updates).to_csv(OUT / "updates.csv", index=False)
    fits = [json.loads(p.read_text()) for p in sorted((OUT / "models").glob("*.json"))]
    write(OUT / "fits.json", fits)
    write(
        OUT / "checks.json",
        [json.loads(p.read_text()) for p in sorted((OUT / "checks").glob("*.json"))],
    )
    write(
        OUT / "cost.json",
        dict(
            summed_job_seconds=sum(d["seconds"] for d in jobs),
            summed_fit_seconds=sum(d["seconds"] for d in fits),
            summed_update_seconds=sum(d["update_seconds"] for d in jobs),
            max_ap_roc_error=float(df.check.max()),
            evaluation_and_wait_elapsed=time.monotonic() - tic,
        ),
    )


if __name__ == "__main__":
    main()
