"""CPU or GPU dependency runner for this single, fixed, training-free study."""

import argparse
import os
import subprocess
import sys
import time


def phase(name, n, out, shard=True, gpu=False):
    logdir = out / "log"
    logdir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    jobs = []
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "1"
    devices = env.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if gpu and n > len(devices):
        raise ValueError("Choose a device count within the visible devices")
    for i in range(n):
        cmd = [sys.executable, "-u", "-m", f"{__package__}.{name}"]
        if shard:
            cmd.extend([str(i), str(n)])
        if gpu:
            env["CUDA_VISIBLE_DEVICES"] = devices[i]
        path = logdir / f"{name}{i}.log"
        with path.open("wb") as f:
            jobs.append(
                (
                    subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT),
                    path,
                )
            )
    failures = [p for job, p in jobs if job.wait()]
    if failures:
        raise RuntimeError(f"{name} failed. Check {failures}")
    print(f"{name}  {time.monotonic() - started:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "fields", "summaries", "all"])
    parser.add_argument("--gpus", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    from .common import LAYER, OUT, PLAN

    if args.stage in ("plan", "all"):
        phase("match", 5, OUT)
    if args.stage in ("fields", "all"):
        if (
            len(list(PLAN.glob("*_public.npz"))) != 29
            or len(list(PLAN.glob("*_query.npz"))) != 29
        ):
            raise RuntimeError("Verify the 58 common plans before accessing scores")
        phase("extract", args.gpus, OUT, gpu=True)
        phase("endpoint", args.gpus, OUT, gpu=True)
    if args.stage in ("summaries", "all"):
        if not (LAYER / "HAI.npz").exists():
            raise RuntimeError("Recover the missing fields first")
        phase("proxy", 1, OUT, False)
        phase("mechanism", 1, OUT, False)
        phase("real", 5, OUT)
        phase("rank_uncertainty", 7, OUT)
        phase("aggregate", 1, OUT, False)
        phase("audit", 1, OUT, False)
        phase("checks", 1, OUT, False)


if __name__ == "__main__":
    main()
