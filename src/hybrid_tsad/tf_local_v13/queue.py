"""One work-conserving lease per logical task, with independent failures."""

import fcntl
import os
import subprocess
import sys
import time

from .plan import ROOT, SEEDS, jobs, write


def queue(mode):
    tasks = [(f"cache/{k}", [], ["cache", str(k)]) for k in SEEDS]
    if mode == "train":
        tasks.extend(
            (j["run"], [f"cache/{j['seed']}"], ["train", str(j["seed"]), j["name"]])
            for j in jobs()
        )

    def done(s):
        return (ROOT / s / "done.json").exists()

    failed = set()
    while True:
        for name, deps, cmd in tasks:
            if done(name) or name in failed or not all(map(done, deps)):
                continue
            path = ROOT / name
            path.mkdir(exist_ok=True, parents=True)
            with (path / "lease").open("a") as fd:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if done(name):
                    continue
                start = time.time()
                print("start", name, flush=True)
                log = path / (str(time.time_ns()) + ".log")
                with log.open("xb") as f:
                    rc = subprocess.call(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "hybrid_tsad.tf_local_v13." + cmd[0],
                            *cmd[1:],
                        ],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )
                write(
                    log.with_suffix(".attempt.json"),
                    dict(
                        name=name,
                        device=os.environ["CUDA_VISIBLE_DEVICES"],
                        status=rc,
                        start=start,
                        seconds=time.time() - start,
                    ),
                )
                if rc:
                    failed.add(name)
                print("exit", name, rc, time.time() - start, flush=True)
                break
        else:
            break
    print("drained", failed)


if __name__ == "__main__":
    queue(sys.argv[1])
