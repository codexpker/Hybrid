"""One worker per visible GPU. Filesystem locks auto-release on driver exit."""

import fcntl
import json
import subprocess
import sys
import time

from .data import tasks
from .guided_real import execute
from .guided_train import OUT, Trial


def source(arm):
    return Trial.endpoint(arm, "source") / "done.json"


def choose():
    if all(source(a).exists() for a in ("B1", "B2")):

        def best(a):
            return min(
                row["select"]
                for row in json.loads(source(a).with_name("curve.json").read_text())
            )

        return min(("B1", "B2"), key=best)


def scored(arm, seed, stage, t):
    return (OUT / "banks" / arm / str(seed) / stage / (t + ".json")).exists()


def jobs(training, exclude):
    arm = choose()
    if training:
        if arm is None:
            return
        if not source(arm + "time").exists():
            yield ("source", arm + "time")
        if not all(scored(a, 2025, "Z", "PSM") for a in ("B1", "B2")):
            return
        for t in [None] + tasks():
            mode = "S" if t is None else "U"
            if not (Trial.endpoint(arm, mode, t) / "done.json").exists():
                yield (mode, arm) if t is None else (mode, arm, t)
        return
    for t in tasks():
        if arm:
            for mode in ("S", "U"):
                if (
                    Trial.endpoint(arm, mode, t if mode == "U" else None) / "done.json"
                ).exists() and not scored(arm, 2025, mode, t):
                    yield (arm, 2025, mode, t)
        for a in ["B1", "B2"] + ([arm + "time"] if arm else []):
            if source(a).exists() and not scored(a, 2025, "Z", t):
                yield (a, 2025, "Z", t)
        for seed in range(2026 if exclude else 2025, 2028):
            if not scored("C", seed, "Z", t):
                yield ("C", seed, "Z", t)


def worker(training, exclude):
    root = OUT / "locks"
    root.mkdir(exist_ok=True, parents=True)
    while True:
        for job in jobs(training, exclude):
            path = root / "_".join(map(str, job))
            with path.open("a") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if job not in jobs(training, exclude):
                    continue
                print(time.ctime(), job, flush=True)
                if training:
                    subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "hybrid_tsad.lag_masked.guided_train",
                            *job,
                        ],
                        check=True,
                    )
                else:
                    execute(*job[:3], [job[3]])
                break
        else:
            arm = choose()
            if (
                arm
                and source(arm + "time").exists()
                and all(
                    (Trial.endpoint(arm, "U", t) / "done.json").exists()
                    for t in tasks()
                )
                and not list(jobs(training, exclude))
            ):
                return
            time.sleep(12)


if __name__ == "__main__":
    worker(sys.argv[1] == "training", "skip25" in sys.argv)
