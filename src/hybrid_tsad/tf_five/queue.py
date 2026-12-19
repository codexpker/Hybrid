"""Work conserving local queue, a single coordinator per stage and durable per-job markers."""

import fcntl
import sys, subprocess, os, time
from concurrent.futures import ThreadPoolExecutor
from .plan import ROOT, manifest, read, write, digest, verify


def worker(device, stage, job):
    d = ROOT / job["run"]
    d.mkdir(parents=True, exist_ok=True)
    key = str(time.time_ns())
    start = time.time()
    mod = {"v9": "training", "v10": "adapt", "probe": "adapt"}.get(stage, stage)
    cmd = [sys.executable, "-u", "-m", "hybrid_tsad.tf_five." + mod, job["run"]]
    with (d / (key + ".log")).open("xb") as f:
        p = subprocess.run(
            cmd,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device)),
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    write(
        d / (key + ".attempt.json"),
        dict(
            run=job["run"],
            start=start,
            device=device,
            seconds=time.time() - start,
            status=p.returncode,
        ),
    )
    return p.returncode


def queue(stage, jobs, devices):
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / (stage + ".pid")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert len(set(j["run"] for j in jobs)) == len(jobs)
    failed = set()
    busy = {}
    done = set()
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        while True:
            for gpu in list(busy):
                j, f = busy[gpu]
                if f.done():
                    code = f.result()
                    if code:
                        failed.add(j["run"])
                    print("exit", gpu, j["run"], code, flush=True)
                    del busy[gpu]
            todo = []
            for j in jobs:
                name = j["run"]
                p = ROOT / name / "done.json"
                if (
                    name in done
                    or name in failed
                    or name in [x[0]["run"] for x in busy.values()]
                ):
                    continue
                if p.exists():
                    t = read(p)
                    assert t["run"] == name
                    if stage in ("v9", "v10"):
                        assert (
                            t["completed"] == j["steps"]
                            and t["sha"] == digest(p.parent / "final.pt")
                            and t["lock"] == digest(ROOT / "lock.json")
                        )
                    done.add(name)
                    continue
                if (
                    stage == "v9"
                    and j["phase"].startswith("H")
                    and j["init"] not in done
                ):
                    continue
                todo.append(j)
            for gpu in devices:
                if gpu not in busy and todo:
                    j = todo.pop(0)
                    print("start", gpu, j["run"], flush=True)
                    busy[gpu] = (j, executor.submit(worker, gpu, stage, j))
            if not busy:
                if stage == "v9" and any(
                    j["run"] not in failed | done and j["init"] in done for j in jobs
                ):
                    continue
                break
            time.sleep(1)
    assert len(done) == len(jobs), (failed, len(done), len(jobs))
    if stage in ("v9", "v10"):
        verify(stage, [read(ROOT / j["run"] / "done.json") for j in jobs])
    print("complete", stage, len(done))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "v10":
        assert (ROOT / "parents.json").exists()
    jobs = manifest()[stage]
    if stage == "v9":
        jobs.sort(key=lambda j: (j["phase"].startswith("R"), j["seed"]))
    queue(stage, jobs, list(map(int, sys.argv[2:] or "0123")))
