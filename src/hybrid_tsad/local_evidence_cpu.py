"""Overlap fixed CPU evaluations with score generation; resume by complete receipts."""

import concurrent.futures as futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run():
    root = Path("results/local_evidence_v1")
    spec = json.loads(Path("results/timeradar_history_smd28_v1/contract.json").read_text())
    todo = set(spec["entities"])

    def evaluate(task):
        with (root / "logs" / ("metrics_" + task + ".log")).open("a") as f:
            subprocess.run(
                [sys.executable, "-m", "hybrid_tsad.local_evidence_metrics", ".", task],
                check=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                stdout=f,
                stderr=f,
            )

    with futures.ThreadPoolExecutor(4) as pool:
        tasks = []
        while todo:
            for task in list(todo):
                sub = root / "targets" / task
                if (sub / "eval.json").exists():
                    todo.remove(task)
                    continue
                if not (sub / "full/receipt.json").exists():
                    continue
                receipt = json.loads((sub / "full/receipt.json").read_text())
                if receipt["support"] and not (sub / "initial/receipt.json").exists():
                    continue
                tasks.append(pool.submit(evaluate, task))
                todo.remove(task)
            for task in tasks:
                if task.done():
                    task.result()
            if todo:
                time.sleep(10)
        for task in tasks:
            task.result()
    while not (root / "QUEUE_COMPLETE").exists():
        time.sleep(10)
    for task in ("PSM", "SWAT"):
        if not (root / "targets" / task / "order_eval.json").exists():
            subprocess.run(
                [sys.executable, "-m", "hybrid_tsad.local_evidence_metrics", ".", task, "--order"],
                check=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            )
    (root / "CPU_COMPLETE").write_text("All SMD and order ablation metrics evaluated\n")


if __name__ == "__main__":
    run()
