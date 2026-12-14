"""Follow four independent seed-2025 lanes. Never use target scores as dependencies."""

import sys
import time
import subprocess
import os
from pathlib import Path

root = Path("results/lag_masked_innovation_v1")


def wait(f):
    for _ in range(3600):
        if f.is_file():
            return
        time.sleep(3)
    raise TimeoutError(f)


def job(gpu, mod, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    name = ".".join((mod, *args))
    log = root / (name + ".log")
    print(name, gpu, time.ctime(), flush=True)
    with log.open("a") as stream:
        return subprocess.Popen(
            [sys.executable, "-u", "-m", __package__ + ".innovation_" + mod, *args],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
        )


if __name__ == "__main__":
    cell, phase = sys.argv[1:]
    gpu = "DCBA".index(cell)
    if phase == "synthetic":
        wait(root / "syn" / cell / "2025" / "final.pt")
        wait(root / "syn" / cell / "2025" / "selected.pt")
        if job(gpu, "mechanism", cell).wait():
            raise RuntimeError(("mechanism", cell))
    elif phase == "real":
        wait(root / "real" / cell / "source" / "done.json")
        children = [job(gpu, "real", cell, "Z"), job(gpu, "diagnose", cell, "Z")]
        if cell == "D":
            for device, state in enumerate(["S", "U"], 2):
                children.append(job(device, "train", state, cell))
            for device, state in enumerate(["S", "U"], 2):
                wait(
                    root
                    / "real"
                    / cell
                    / ("S" if state == "S" else "U_PSM")
                    / "done.json"
                )
                children.extend(
                    [
                        job(device, "real", cell, state),
                        job(device, "diagnose", cell, state),
                    ]
                )
        if any([p.wait() for p in children]):
            raise RuntimeError(("real", cell))
    else:
        raise ValueError(phase)
