"""One worker per GPU. Require a verified receipt before dependent work."""

import sys
import time
import os
import subprocess
import hashlib
from .time_balance import JOBS, ROOT, folder, write, read


def worker(kind):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    for i, (d, s, k) in enumerate(JOBS):
        base = folder(d, s, k)
        if kind == "train":
            done = base / "done.json"
        else:
            done = base / (kind + ".json")
            if not (base / "done.json").exists():
                continue
        if done.exists():
            continue
        lock = ROOT / f"{kind}{i}.state"
        try:
            lock.touch(exist_ok=False)
        except FileExistsError:
            continue
        if done.exists():
            continue
        t = time.time()
        log = lock.with_suffix(".log")
        cmd = [
            sys.executable,
            "-u",
            "-m",
            __package__ + ".time_balance" + ("" if kind == "train" else "_" + kind),
            str(i),
        ]
        for attempt in range(2):
            row = dict(
                job=i,
                gpu=gpu,
                domain=d,
                seed=s,
                stage=k,
                start=t,
                command=cmd[2:],
                attempt=attempt + 1,
                status="running",
            )
            write(lock, row)
            with log.open("a") as out:
                r = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
            ok = r.returncode == 0 and done.exists()
            if ok and kind == "train":
                ok = (
                    read(done)["checkpoint"]
                    == hashlib.sha256((base / "final.pt").read_bytes()).hexdigest()
                )
            write(
                lock,
                dict(
                    row,
                    status="complete" if ok else "failed",
                    end=time.time(),
                    code=r.returncode,
                ),
            )
            if ok:
                break
            if (
                "out of memory" in log.read_text().lower()
                and not (base / "curve.jsonl").exists()
                and not attempt
            ):
                time.sleep(120)
            else:
                raise RuntimeError(f"inspect {log}")


if __name__ == "__main__":
    worker(sys.argv[1])
