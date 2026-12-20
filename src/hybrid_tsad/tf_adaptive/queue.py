"""One work-conserving lease per logical task, with independent failures."""

import os, sys, subprocess, time, fcntl
from .plan import ROOT, SEEDS, ROWS, jobs, write


def queue(mode):
    tasks = []
    for k in SEEDS:
        for role in ["H0", "H1"]:
            tasks.append((f"cache/{k}/{role}", [], ["cache", str(k), role]))
    if mode == "train":
        for j in jobs():
            k = j["seed"]
            a = j["name"].split(".")[0]
            dep = [f"cache/{k}/H0"]
            if j["kind"] == "H1":
                dep.append(f"cache/{k}/H1")
                if a in ROWS[2:]:
                    dep.append(f"jobs/{k}/{a}")
            tasks.append((j["run"], dep, ["train", str(k), j["name"]]))
    tasks.sort(
        key=lambda x: (
            0
            if x[0].endswith("/H0")
            else 1
            if x[2][0] == "cache"
            else 2
            if "." not in x[2][-1]
            else 3
        )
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
                            "hybrid_tsad.tf_adaptive." + cmd[0],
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
            if (
                mode == "train"
                and any(not done(j["run"]) and j["kind"] == "H0" for j in jobs())
                and not failed
            ):
                if any((ROOT / j["run"] / "done.json").exists() for j in jobs()):
                    time.sleep(0.3)
                    continue
            break
    print("drained", failed)


if __name__ == "__main__":
    queue(sys.argv[1])
