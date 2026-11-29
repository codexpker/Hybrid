"""Four-lane queue for the predefined F, structure and public-score work."""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import json
import os
from pathlib import Path
import subprocess
import sys


MODULE="hybrid_tsad.timeradar_history_paper"


def f_dir(root,task,method):
    names={"native_F":"F_native_full_normal_block","history_F":"F_history_full_normal_block",
           "no_project_source_F":"F_history_official_initialization_full_normal_block",
           "normal_only_F":"F_history_full_normal_block_normal_only"}
    name=names[method.removeprefix("revised_")]
    return root/task/(name+"_decoder_rank" if method.startswith("revised_") else name)


def jobs(out,contract,smd):
    first_smd=next(d for d in contract["tasks"] if d not in ("PSM","SWAT"))
    initial=[("fit","PSM","history_F"),("fit","SWAT","native_F"),
             ("fit",first_smd,"no_project_source_F"),("fit","source","self_history"),
             ("fit","source","fine_history")]
    fit_jobs=[("fit",d,arm) for d in contract["tasks"] for arm in contract["F_arms"]
              if arm!="normal_only_F" or d in ("PSM","SWAT")]
    fit_jobs=initial+[j for j in fit_jobs if j not in initial]
    assert len(fit_jobs)==40
    score_jobs=[]
    for _,d,m in fit_jobs:
        if d=="source":
            score_jobs.extend(("score",d0,m,"structure",i,n)
                              for d0,n in (("PSM",4),("SWAT",20)) for i in range(n))
        else:
            n={"PSM":3,"SWAT":15}.get(d,1)
            score_jobs.extend(("score",d,m,"F",i,n) for i in range(n))
    public=[("score",d,m,"public",i,n) for d,item in smd["entities"].items()
            for n in (max(1,(item["roles"]["TEST"][1]+19999)//20000),)
            for m in ("native","history","official") for i in range(n)]
    # Interleave independent public scoring with fitting.
    result=list(fit_jobs[:4])
    for i,j in enumerate(fit_jobs[4:]):
        result.append(j)
        result.extend(public[i*3:i*3+3])
    result.extend(score_jobs)
    result.extend(public[(len(fit_jobs)-4)*3:])
    assert len(result)==len(set(result))
    return result


def revision_jobs(tasks):
    arms=("revised_history_F","revised_no_project_source_F")
    assert len(tasks)==12 and tasks[:2]==["PSM","SWAT"]
    fits=[("fit",d,m) for d in tasks for m in arms]
    scores=[]
    for shard in range(15):
        for d in tasks:
            n={"PSM":3,"SWAT":15}.get(d,1)
            if shard<n:
                scores.extend(("score",d,m,"F",shard,n) for m in arms)
    return fits+scores


def run(workspace,out,revision=False):
    paper=json.loads((out/"paper_contract.json").read_text())
    smd=json.loads((workspace/"results/timeradar_history_smd28_v1/contract.json").read_text())
    pending=revision_jobs(paper["tasks"]) if revision else jobs(out,paper,smd)
    def ready(job):
        if job[0]=="fit" or job[3]=="public":
            return True
        _,d,m,p,*_=job
        folder=out/"source"/m if p=="structure" else f_dir(out,d,m)
        return (folder/"receipt.json").is_file()

    def launch(gpu,job):
        action,d,m,*tail=job
        args=[sys.executable,"-u","-m",MODULE,action,str(workspace),str(out),"--task",d,"--method",m]
        if tail:
            panel,i,n=tail
            args += ["--panel",panel,"--part",str(i),"--parts",str(n)]
        env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"1",
             "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
        log=out/"logs"/("_".join(map(str,job))+".log")
        with log.open("ab") as f:
            subprocess.run(args,env=env,cwd=workspace,stdout=f,stderr=subprocess.STDOUT,check=True)

    devices=list(range(4))
    running={}
    errors=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        while pending or running:
            while devices:
                i=next((i for i,j in enumerate(pending) if ready(j)),None)
                if i is None:
                    break
                job,gpu=pending.pop(i),devices.pop(0)
                print("START",gpu,job,flush=True)
                running[pool.submit(launch,gpu,job)]=(gpu,job)
            if not running:
                break
            done,_=wait(running,return_when=FIRST_COMPLETED)
            for f in done:
                gpu,job=running.pop(f)
                devices.append(gpu)
                try:
                    f.result()
                except Exception as e:
                    errors.append((job,str(e)))
                    print("FAILED",job,e,flush=True)
                else:
                    print("DONE",job,flush=True)
    (out/"queue_status.json").write_text(json.dumps(dict(failed=errors,blocked=pending,
        complete=not(errors or pending)),indent=2)+"\n",encoding="utf-8")
    if errors or pending:
        raise RuntimeError("Some jobs are incomplete. See queue_status.json and task logs.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--revision",action="store_true")
    a=p.parse_args()
    run(a.workspace.resolve(),a.output.resolve(),a.revision)
