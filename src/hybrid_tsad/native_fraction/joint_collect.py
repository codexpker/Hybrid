"""Independent target-label side; consume sealed per-weight scores only."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .joint_trajectory import OUT, ARMS, SEEDS
from .revision_metrics import measure
from .train import digest, write


def main(out=OUT, arms=ARMS):
    start = time.monotonic()
    expected = len(SEEDS) * (30 * len(arms) + 12)
    with ProcessPoolExecutor(10) as workers:
        while True:
            paths = sorted((out / "banks").glob("*/*/receipt.json"))
            pending = [
                p
                for p in paths
                if time.time() - p.stat().st_mtime > 1
                and not p.with_name("metrics.csv").exists()
            ]
            list(workers.map(measure, pending))
            if len(paths) == expected and all(
                p.with_name("metrics.csv").exists() for p in paths
            ):
                break
            time.sleep(3)
    tables = []
    jobs = []
    changes = []
    for path in paths:
        j = json.loads(path.read_text())
        assert j["bank"] == digest(path.with_name("scores.npz"))
        df = pd.read_csv(path.with_name("metrics.csv")).assign(init=j["init"])
        assert set(df.bank) == {j["bank"]}
        tables.append(df)
        jobs.append(
            {
                k: j[k]
                for k in (
                    "task",
                    "variant",
                    "seed",
                    "init",
                    "seconds",
                    "prepare_and_update_seconds",
                    "parent",
                    "bank",
                )
            }
        )
        for mode, w in j["weights"].items():
            w = np.array(w)
            changes.append(
                dict(
                    task=j["task"],
                    seed=j["seed"],
                    init=j["init"],
                    mode=mode,
                    steps=j["steps"][mode],
                    intercept=np.linalg.norm(w[:, 0]),
                    level=np.linalg.norm(w[:, 1]),
                    shape=np.linalg.norm(w[:, 2]),
                    lag=np.linalg.norm(w[:, 3]),
                    prior_contrast=w[0, 4] - w[1, 4],
                )
            )
    result = pd.concat(tables, ignore_index=True)
    assert not result.duplicated(
        ["task", "seed", "init", "variant", "name", "panel"]
    ).any()
    result.to_csv(out / "entity.csv", index=False)
    pd.DataFrame(jobs).to_csv(out / "banks.csv", index=False)
    pd.DataFrame(changes).to_csv(out / "updates.csv", index=False)
    sources = [
        json.loads(p.read_text())
        for p in sorted((out / "models").glob("*/receipt.json"))
    ]
    assert len(sources) == len(arms) * len(SEEDS) and all(
        len({s["plan"] for s in sources if s["seed"] == seed}) == 1 for seed in SEEDS
    )
    write(out / "sources.json", sources)
    write(
        out / "cost.json",
        dict(
            source_seconds=sum(s["seconds"] for s in sources),
            target_seconds=sum(j["seconds"] for j in jobs),
            prepare_update_seconds=sum(j["prepare_and_update_seconds"] for j in jobs),
            collector_wall_seconds=time.monotonic() - start,
            max_independent_rank_error=float(result.check.max()),
        ),
    )


if __name__ == "__main__":
    main()
