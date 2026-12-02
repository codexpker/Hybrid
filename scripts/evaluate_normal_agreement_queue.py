"""CPU evaluation can overlap later devices' feature extraction."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def main():
    out = Path("results/normal_agreement_target_v1")
    tasks = list(
        csv.DictReader(Path("results/local_evidence_v1/published/support.csv").open())
    )
    pending = {
        (row["task"], s)
        for row in tasks
        for s in (
            ["full", "initial"] if row["eligible"].lower() == "true" else ["full"]
        )
    }
    failed = []

    def evaluate(d, s):
        with (out / "logs" / f"eval_{d}_{s}.log").open("a") as log:
            result = subprocess.run(
                [sys.executable, "-m", "hybrid_tsad.normal_agreement_metrics", d, s],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                stdout=log,
                stderr=log,
            )
        return result.returncode

    pool = ThreadPoolExecutor(max_workers=4)
    active = {}
    while pending or active:
        for key, f in list(active.items()):
            if f.done():
                if f.result():
                    failed.append(key)
                del active[key]
        for key in sorted(pending):
            path = out / "targets" / key[0] / key[1]
            if (path / "eval.json").is_file():
                pending.remove(key)
                continue
            parts = sorted(path.glob("bank_*.json"))
            if parts and len(parts) == json.loads(parts[0].read_text())["parts"]:
                active[key] = pool.submit(evaluate, *key)
                pending.remove(key)
        if failed:
            raise RuntimeError(failed)
        if pending or active:
            time.sleep(5)


if __name__ == "__main__":
    main()
