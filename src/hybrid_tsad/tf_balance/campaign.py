"""Run one process per lane. Reuse the original public scorer without labels."""

import time
import sys
from functools import partial
import torch
from ..conditional_response.campaign import wait
from ..conditional_local_events.score import run
from .train import ROOT, load
from .diagnostics import run as evaluate


def worker(lane):
    assert lane in range(4)
    if lane:
        arm = "RBC"[lane - 1]
        wait(ROOT / arm / "Z.json")
        evaluate(arm)
        torch.cuda.empty_cache()
    for arm in "RBC":
        dest = ROOT / arm
        wait(dest / "Z.json")
        if (dest / f"lane{lane}/done.json").exists():
            continue
        print(arm, lane, time.ctime())
        torch.cuda.reset_peak_memory_stats()
        run(lane, folder=dest, loader=partial(load, arm), include_mechanisms=False)
    print("sealed", lane, time.ctime())


if __name__ == "__main__":
    torch.set_num_threads(1)
    worker(int(sys.argv[1]))
