"""Resume independent normal-agreement work within the cumulative GPU process-time cap."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

OUT = Path("results/normal_agreement_target_v1")
LOG = OUT / "logs"
REMAINING = (24 - 16.42555237445594) * 3600


def elapsed(path):
    if not path.exists() or not path.read_text().strip():
        return 0.0
    return float(path.read_text().strip().splitlines()[-1])


def log(event):
    with (OUT / "queue.jsonl").open("a") as f:
        f.write(json.dumps(event) + "\n")


def main():
    with Path("results/local_evidence_v1/published/support.csv").open() as f:
        rows = list(csv.DictReader(f))
    devices = sorted(r["task"] for r in rows if r["task"].startswith("machine-"))
    eligible = {r["task"] for r in rows if r["eligible"].lower() == "true"}
    assert len(devices) == 28 and len(eligible) == 12
    tasks = ["PSM", "SWAT"] + devices
    jobs = []
    for d in tasks:
        for state in (["full", "initial"] if d in eligible else ["full"]):
            p = OUT / "targets" / d / state
            args = [d, state]
            jobs.append(
                (
                    args + ["train"],
                    p / "train.json",
                    [OUT / state / "condition.json"],
                    True,
                )
            )
            jobs.append(
                (
                    args + ["adapt"],
                    p
                    / (
                        "normal.json"
                        if state == "full" and d in eligible
                        else "F.json" if state == "initial" else "U.json"
                    ),
                    [p / "train.json", OUT / state / "identity.json"],
                    False,
                )
            )
            parts = 8 if d == "SWAT" else 2 if d == "PSM" else 1
            selected = jobs[-1][1]
            for part in range(parts):
                jobs.append(
                    (
                        args + ["score", str(part), str(parts)],
                        p / f"bank_{part:03d}.json",
                        [selected],
                        True,
                    )
                )
    active = {}
    failed = set()
    t0 = time.monotonic()
    while True:
        for key, (proc, start, gpu) in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            wall = time.monotonic() - start
            (LOG / (key + (".time" if gpu is not None else ".cpu"))).write_text(
                str(wall)
            )
            log(dict(job=key, returncode=rc, seconds=wall, gpu=gpu))
            del active[key]
            if rc:
                failed.add(key)
        total = sum(elapsed(f) for f in LOG.glob("*.time"))
        used = {gpu for _, _, gpu in active.values() if gpu is not None}
        # Independently launched source preparation is charged by GNU time when finished.
        preparing = {
            g
            for g, s in enumerate(("full", "initial"))
            if elapsed(LOG / f"source_{s}.time") == 0
        }
        pending_seconds = sum(
            time.monotonic() - s for _, s, g in active.values() if g is not None
        )
        if total + pending_seconds >= REMAINING - 12:
            for proc, _, gpu in active.values():
                if gpu is not None:
                    proc.terminate()
            if active:
                time.sleep(1)
                continue
            log(dict(reason="budget", gpu_seconds=total))
            break
        if not active and failed:
            log(dict(reason="repair_required", jobs=sorted(failed)))
            break
        pending = [j for j in jobs if not j[1].exists()]
        if not pending and not active:
            break
        if any(j[0][0] in ("PSM", "SWAT") for j in pending):
            pending = [j for j in pending if j[0][0] in ("PSM", "SWAT")]
        for args, dest, deps, needs_gpu in pending:
            key = "_".join(args)
            if key in active or key in failed or any(not p.exists() for p in deps):
                continue
            available = sorted(set(range(4)) - used - preparing)
            if needs_gpu and not available:
                continue
            if not needs_gpu and sum(g is None for _, _, g in active.values()) >= 4:
                continue
            gpu = available[0] if needs_gpu else None
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu),
            }
            with (LOG / (key + ".log")).open("a") as out:
                proc = subprocess.Popen(
                    [sys.executable, "-m", "hybrid_tsad.normal_agreement_score", *args],
                    stdout=out,
                    stderr=out,
                    env=env,
                )
            active[key] = (proc, time.monotonic(), gpu)
            if gpu is not None:
                used.add(gpu)
            log(dict(job=key, gpu=gpu, pid=proc.pid))
        if (
            not active
            and not preparing
            and pending
            and not any(all(p.exists() for p in j[2]) for j in pending)
        ):
            raise RuntimeError("Pending prerequisites missing")
        time.sleep(1)
    print("Queue finished", time.monotonic() - t0, flush=True)


if __name__ == "__main__":
    main()
