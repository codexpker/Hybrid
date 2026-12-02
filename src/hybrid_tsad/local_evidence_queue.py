"""One bounded inference queue. Independent tasks reuse sealed source and raw V banks."""

import concurrent.futures as pool
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path("results/local_evidence_v1")
LOG = ROOT / "logs"
BUDGET_SECONDS = 12.8 * 3600  # excludes earlier stages, conservatively reserved separately
LOCK = threading.Lock()
ACTIVE = {}
LEDGER = ROOT / "queue.jsonl"


def completed_seconds():
    return (
        sum(json.loads(line)["seconds"] for line in LEDGER.read_text().splitlines())
        if LEDGER.exists()
        else 0.0
    )


def charge():
    return completed_seconds() + sum(time.monotonic() - start for start in ACTIVE.values())


def call(gpu, module, args, label):
    with LOCK:
        if charge() >= BUDGET_SECONDS - 8:
            raise TimeoutError("Reserved formal inference budget reached")
        ACTIVE[gpu] = time.monotonic()
    cmd = [sys.executable, "-m", "hybrid_tsad.local_evidence_" + module, ".", *map(str, args)]
    code = -1
    with (LOG / (label + ".log")).open("a") as f:
        p = subprocess.Popen(
            cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=f, stderr=f
        )
        try:
            while p.poll() is None:
                with LOCK:
                    exhausted = charge() >= BUDGET_SECONDS - 8
                if exhausted:
                    p.terminate()
                    p.wait()
                    raise TimeoutError("Reserved formal inference budget reached")
                time.sleep(1)
            code = p.returncode
        finally:
            with LOCK:
                dt = time.monotonic() - ACTIVE.pop(gpu)
                with LEDGER.open("a") as record:
                    record.write(json.dumps(dict(job=label, gpu=gpu, seconds=dt, code=code)) + "\n")
    if code:
        raise RuntimeError(f"{label} exited {code}")


def main():
    smd = json.loads(Path("results/timeradar_history_smd28_v1/contract.json").read_text())[
        "entities"
    ]
    jobs = queue.Queue()
    for d in sorted(smd):
        jobs.put((d, "full", 4 if d == "machine-1-1" else 1))
    for d in sorted(smd):
        if Path(
            "results/timeradar_history_paper_v1", d, "F_support_full_normal_block/support.json"
        ).exists():
            jobs.put((d, "initial", 1))
    # Farm independent order-only inference by temporal shard.
    order_jobs = queue.Queue()
    for d, n in (("PSM", 4), ("SWAT", 16)):
        for i in range(n):
            order_jobs.put((d, i, n))

    def worker(gpu):
        while True:
            try:
                d, state, n = jobs.get_nowait()
            except queue.Empty:
                break
            for i in range(n):
                if not (ROOT / "variance" / d / state / (str(i) + ".json")).exists():
                    call(gpu, "variance", [d, state, i, n], f"variance_{d}_{state}_{i}")
            if not (ROOT / "variance" / d / (state + ".npz")).exists():
                call(gpu, "variance", ["join", d, state], f"join_{d}_{state}")
            if not (ROOT / "targets" / d / state / "receipt.json").exists():
                call(gpu, "target", [d, state], f"target_{d}_{state}")
        while True:
            try:
                d, i, n = order_jobs.get_nowait()
            except queue.Empty:
                return
            if not (ROOT / "variance" / d / "no_order" / (str(i) + ".json")).exists():
                call(gpu, "variance", [d, "no_order", i, n], f"order_{d}_{i}")

    with pool.ThreadPoolExecutor(4) as threads:
        workers = [threads.submit(worker, i) for i in range(4)]
        for f in pool.as_completed(workers):
            f.result()
    for d in ("PSM", "SWAT"):
        call(0, "variance", ["join", d, "no_order"], "join_order_" + d)
    (ROOT / "QUEUE_COMPLETE").write_text("Inference and required target endpoints completed\n")


if __name__ == "__main__":
    main()
