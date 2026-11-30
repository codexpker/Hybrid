"""Schedule the six source continuations and their fixed Z score jobs on four GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import subprocess
import sys


MODULE = "hybrid_tsad.timeradar_history_source_budget"


def schedule(out, workspace):
    contract=json.loads((out/"budget_contract.json").read_text())
    fold_plan=json.loads((workspace/"results/timeradar_history_smd28_v1/contract.json").read_text())
    arms={k:v["arms"] for k,v in contract["folds"].items()}
    fits=[("fit",fold,arm,None,None,None) for arm in ("native","history") for fold in arms]
    fits.extend(("fit","tep_smd",arm,None,None,None) for arm in arms["tep_smd"][2:])
    probes=[("probe","tep_smd",None,d,None,None) for d in ("PSM","SWAT")]
    targets={"tep_smd":{"PSM":4,"SWAT":24},"tep_hai":{
        d:(spec["roles"]["TEST"][1]+17999)//18000 for d,spec in fold_plan["entities"].items()}}
    scores=[("score",fold,arm,task,part,n) for fold,tasks in targets.items()
            for task,n in tasks.items() for arm in arms[fold] for part in range(n)]
    assert len(fits)==6
    return fits+probes+scores


def run(workspace,out):
    pending=schedule(out,workspace)

    def trained(fold,arm):
        return (out/fold/"source"/arm/"receipt.json").is_file()

    def ready(job):
        action,fold,arm,*_=job
        if action=="fit":
            return True
        if action=="probe":
            return all(trained(fold,a) for a in ("native","history"))
        return trained(fold,arm)

    def command_for(job):
        action,fold,arm,task,part,parts=job
        command=[sys.executable,"-u","-m",MODULE,action,str(workspace),str(out),"--fold",fold]
        if arm is not None:
            command.extend(["--arm",arm])
        if task is not None:
            command.extend(["--task",task])
        if parts is not None:
            command.extend(["--part",str(part),"--parts",str(parts)])
        return command

    run_jobs(workspace,out,pending,ready,command_for)


def run_jobs(workspace,out,pending,ready,command_for):
    devices=list(range(4))
    active={}
    failed=[]
    (out/"logs").mkdir(parents=True,exist_ok=True)

    def launch(device,job):
        env={**os.environ,"CUDA_VISIBLE_DEVICES":str(device),"OMP_NUM_THREADS":"1",
             "MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
        name="_".join(str(v) for v in job if v is not None)
        with (out/"logs"/f"{name}.log").open("ab") as log:
            subprocess.run(command_for(job),cwd=workspace,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        while pending or active:
            while devices:
                index=next((i for i,j in enumerate(pending) if ready(j)),None)
                if index is None:
                    break
                job,device=pending.pop(index),devices.pop(0)
                print("START",device,job,flush=True)
                active[pool.submit(launch,device,job)]=(device,job)
            if not active:
                break
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for f in done:
                device,job=active.pop(f)
                devices.append(device)
                try:
                    f.result()
                except subprocess.CalledProcessError as failure:
                    failed.append((job,str(failure)))
                    print("FAILED",job,failure,flush=True)
                else:
                    print("DONE",job,flush=True)
    complete=not(failed or pending)
    (out/"queue_status.json").write_text(json.dumps(dict(complete=complete,failed=failed,blocked=pending),
                                                indent=2)+"\n",encoding="utf-8")
    if not complete:
        raise RuntimeError("See queue status and individual run logs.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.workspace.resolve(),a.output.resolve())
