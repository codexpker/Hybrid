"""Exclusive, resumable orchestration of the preregistered CATCH real-data jobs.

This module changes no model, training plan or selection rule. Workers may join
as GPUs become available; no process belonging to another project is touched.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .external_baselines import OUT, SEED, register
from .data import digest, write


def worker(worker_id):
    config=register()
    jobs=config["tasks"]
    (OUT / "claims").mkdir(parents=True,exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    while True:
        pending=False; acquired=False
        for task in jobs:
            dst=OUT / "CATCH" / task / str(SEED)
            if (dst / "receipt.json").exists():
                continue
            state=OUT / "claims" / (task+".json")
            if state.exists() and json.loads(state.read_text()).get("status")=="failed":
                continue
            pending=True
            with (OUT / "claims" / (task+".lock")).open("a+") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                # Recheck after locking: another worker may have just finished.
                if (dst / "receipt.json").exists():
                    continue
                acquired=True
                entry=dict(task=task,worker=worker_id,worker_pid=os.getpid(),
                    gpu_mask=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    status="running",started=time.time(),registration=digest(OUT / "registration.json"))
                write(state,entry)
                command=[sys.executable,"-u","-m","hybrid_tsad.lag_masked.external_baselines","catch","--task",task]
                log=OUT / "logs" / (task+".log")
                with log.open("a") as f:
                    result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
                entry.update(exit_code=result.returncode,finished=time.time(),
                    status="complete" if result.returncode==0 and (dst / "receipt.json").exists() else "failed")
                if entry["status"]=="complete":
                    rec=json.loads((dst / "receipt.json").read_text())
                    assert rec["status"]=="complete" and rec["bank"]==digest(dst / "scores.npz")
                    entry["receipt"]=digest(dst / "receipt.json")
                write(state,entry)
                print(json.dumps(entry),flush=True)
                break
        if not pending:
            break
        if not acquired:
            time.sleep(30)
    write(OUT / ("worker_"+str(worker_id)+"_done.json"),dict(finished=time.time(),
        failed=[p.stem for p in (OUT / "claims").glob("*.json") if json.loads(p.read_text()).get("status")=="failed"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=int,required=True)
    worker(p.parse_args().worker)
