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


def finalize():
    """Wait for the fixed registrations, then run only sealed-bank CPU collection."""
    config=register();last=None;start=time.time()
    while True:
        complete=[t for t in config["tasks"] if (OUT/"CATCH"/t/str(SEED)/"receipt.json").exists()]
        failed=[p.stem for p in (OUT/"claims").glob("*.json") if json.loads(p.read_text()).get("status")=="failed"]
        status=dict(complete=len(complete),registered=len(config["tasks"]),failed=failed)
        if status!=last:
            write(OUT/"finalizer_status.json",dict(time=time.time(),**status))
            print(json.dumps(status),flush=True);last=status
        if failed:raise RuntimeError("Registered baseline jobs failed; preserve attempts: "+str(failed))
        if len(complete)==len(config["tasks"]):break
        time.sleep(30)
    from .external_baselines import measure
    from .external_comparison import build
    measure()
    destination=Path("results/lag_masked_external_comparison_v1")
    common=destination/"catch_common"
    subprocess.run([sys.executable,"-m","hybrid_tsad.lag_masked.external_common_axis",
                    "--output",str(common)],check=True)
    build(Path("results/lag_masked_v1/published"),destination,
          destination/"supplemental_entity.csv",OUT/"published/entity.csv")
    claims=[json.loads((OUT/"claims"/(t+".json")).read_text()) for t in config["tasks"]]
    assert all(c["status"]=="complete" for c in claims)
    cost=dict(registered_CATCH_tasks=len(claims),
        CATCH_process_seconds_including_startup=sum(c["finished"]-c["started"] for c in claims),
        profile_fit_seconds_lower_bound=sum(json.loads(p.read_text())["seconds"] for p in (OUT/"CATCH").glob("*/profile/receipt.json")),
        profile_startup_not_separately_timed=True,
        wall_seconds_since_finalizer_start=time.time()-start,
        observation_wait_not_compute_cost=True,shared_GPU_load=True)
    write(destination/"completion_and_cost.json",cost)
    print(json.dumps(dict(finalized=True,**cost)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=int)
    p.add_argument("--finalize",action="store_true")
    a=p.parse_args()
    if a.finalize:finalize()
    elif a.worker is not None:worker(a.worker)
    else:p.error("Choose --worker INDEX or --finalize")
