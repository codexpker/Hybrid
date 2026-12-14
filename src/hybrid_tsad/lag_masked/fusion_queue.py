"""Ordered jobs for the fourth card pool. Run once after starting the base workers."""

import os
import subprocess
import sys
import time

from .fusion_train import OUT


def job(module, *args, device=""):
    log = OUT / ("_".join([module, *map(str, args)]) + ".log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
    with log.open("a") as f:
        return subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                __package__ + ".fusion_" + module,
                *map(str, args),
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
        )


def wait(proc):
    for p in proc:
        if p.wait():
            raise RuntimeError(p.args)


if __name__ == "__main__":
    while not (OUT / "time/done.json").exists():
        time.sleep(10)
    procs = [job("time", i, 4, device=i) for i in range(4)]
    procs.append(job("normal", "time", device=0))
    wait(procs)
    wait([job("time", "merge")])
    wait([job("evaluate", "time")])
    print("all matched comparisons complete", flush=True)
