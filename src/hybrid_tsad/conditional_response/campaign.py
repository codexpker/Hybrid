"""Run one worker per GPU; each endpoint owns four public shards."""

import time
import sys
import subprocess
from functools import partial
import torch
from ..conditional_local_events.score import run
from .train import ROOT, load


def wait(path):
    while not path.exists():
        time.sleep(4)


def worker(lane):
    assert lane in range(4)
    mode, job = [
        ("T", "mechanism"),
        ("T", "holdout"),
        ("TF", "mechanism"),
        ("TF", "holdout"),
    ][lane]
    wait(ROOT / mode / "Z.json")
    if not (ROOT / mode / (job + ".json")).exists():
        subprocess.run(
            [sys.executable, "-u", "-m", __package__ + ".diagnostics", mode, job],
            check=True,
        )
    for arm in ("T", "TF"):
        path = ROOT / arm
        wait(path / "Z.json")
        if not (path / f"lane{lane}" / "done.json").exists():
            print("public", arm, time.ctime(), flush=True)
            torch.cuda.reset_peak_memory_stats()
            run(lane, folder=path, loader=partial(load, arm), include_mechanisms=False)
    print("done", lane, time.ctime())


if __name__ == "__main__":
    torch.set_num_threads(1)
    worker(int(sys.argv[1]))
