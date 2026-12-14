"""Post-training queue. Start workers 0..3 alongside the registered six training jobs."""

import os
import sys
import time
import subprocess
from .correspondence_predict import ROOT


def call(job, args):
    print(job, args, flush=True)
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            __package__ + ".correspondence_" + job,
            *args.split(),
        ],
        check=True,
    )


def wait(path):
    while not path.exists():
        time.sleep(6)


def worker(i):
    def ready(tag):
        wait(ROOT / tag / "done.json")

    if i in (0, 1):
        syn = ["SynBase", "SynRelation"][i]
        real = ["RelationS", "GenericS"][i]
        ready(syn)
        call("evaluate", "syn " + syn)
        call("evaluate", "hold " + syn + (" SynZ Z BaseS" if i == 0 else " BaseU"))
        ready(real)
        call("evaluate", "hold " + real)
    elif i == 2:
        for tag in ["RelationU", "GenericU"]:
            ready(tag)
            call("predict", tag + " 0 1")
            call("evaluate", "hold " + tag)
    else:
        while len(list((ROOT / "banks/BaseS").glob("*.json"))) < 67:
            time.sleep(10)
    for tag in ["GenericS", "RelationS"] if i in (1, 3) else ["RelationS", "GenericS"]:
        ready(tag)
        call("predict", tag + " 0 0")
    print("worker complete", i, flush=True)


if __name__ == "__main__":
    lane = int(sys.argv[1])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == str(lane)
    worker(lane)
