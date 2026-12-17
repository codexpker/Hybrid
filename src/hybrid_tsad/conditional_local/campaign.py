"""Resume independent, fixed tasks across lanes. Run one worker per lane."""

import sys
import time
import subprocess
from .train import ROOT


def launch(module, *args):
    cmd = [sys.executable, "-u", "-m", __package__ + "." + module, *map(str, args)]
    print(time.ctime(), cmd, flush=True)
    subprocess.run(cmd, check=True)


def wait_for(paths):
    while not all(p.exists() for p in paths):
        time.sleep(15)


def worker(lane):
    seeds = (2025, 2026, 2027)
    base = ROOT / "full"
    if lane == 3:
        for seed in seeds:
            wait_for([base / str(seed) / "Z.json"])
            launch("evaluate", seed, "full", "Z", "swat")
    else:
        seed = seeds[lane]
        for stage in ("Z", "S", "PSM", "SMD"):
            wait_for([base / str(seed) / "SMD.json"])
            launch("evaluate", seed, "full", stage, "rest")
    (base / f"scored{lane}").touch()
    wait_for([base / f"scored{i}" for i in range(4)])
    if lane != 3:
        launch("evaluate", seeds[lane], "full", "metrics")
    wait_for([base / str(s) / "metrics.csv" for s in seeds])
    arm = ("uniform", "time", "global", "joint")[lane]
    launch("train", 2025, arm)
    launch("evaluate", 2025, arm, "Z")
    launch("evaluate", 2025, arm, "metrics")
    print(time.ctime(), "completed", arm)


if __name__ == "__main__":
    worker(int(sys.argv[1]))
