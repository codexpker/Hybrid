"""Exclusive GPU workers for the registered six endpoints and their diagnostics."""

import argparse
import fcntl
import os
import subprocess
import sys
import time

from .data import write
from .target_components import ROOT, ARMS, checkpoint


def jobs(phase):
    def trained(setting, arm):
        return checkpoint(setting, arm, 0).parent / "done.json"

    ordered = sorted(ARMS, key=lambda pair: pair[0] == "PSM_U")
    if phase == "fit":
        for setting, arm in ordered:
            yield setting + "_" + arm, trained(setting, arm), ROOT / "preflight.json", "target_components", (
                "fit", setting, arm)
    else:
        for action in ("score", "mechanism", "diagnose"):
            for setting, arm in ordered:
                name = setting + "_" + arm
                yield action + "_" + name, ROOT / action / name / "receipt.json", trained(setting, arm), (
                    "target_component_diagnostics"), (action, setting, arm)


def run(phase, gpu):
    queue = ROOT / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    listed = tuple(jobs(phase))
    with (queue / f"gpu{gpu}.lock").open("a+") as device_lock:
        fcntl.flock(device_lock, fcntl.LOCK_EX if phase == "evaluate" else fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            for name, output, prerequisite, module, args in listed:
                error = queue / (name + ".failed.json")
                if output.exists() or not prerequisite.exists() or error.exists():
                    continue
                with (queue / (name + ".lock")).open("a+") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if output.exists() or error.exists():
                        continue
                    start = time.time()
                    meta = dict(phase=phase, gpu=gpu, job=name, pid=os.getpid(), started=start)
                    write(queue / f"gpu{gpu}.json", meta)
                    with (queue / (name + ".log")).open("a") as log:
                        process = subprocess.run([sys.executable, "-m", "hybrid_tsad.lag_masked." + module, *args],
                                                 stdout=log, stderr=subprocess.STDOUT, check=False)
                    receipt = dict(**meta, seconds=time.time() - start, returncode=process.returncode,
                                   produced=output.exists())
                    write(queue / (name + ".run.json"), receipt)
                    if process.returncode or not output.exists():
                        write(error, receipt)
            if all(output.exists() or (queue / (name + ".failed.json")).exists()
                   for name, output, _, _, _ in listed):
                write(queue / f"gpu{gpu}.json", dict(phase=phase, gpu=gpu, job=None))
                return
            time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    parser.add_argument("gpu", type=int)
    args = parser.parse_args()
    run(args.phase, args.gpu)
