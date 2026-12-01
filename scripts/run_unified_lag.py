"""Unified TEP+HAI development: source, native controls, frozen features and Z/U/F."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

PYTHON = sys.executable
PREFIX = "hybrid_tsad.unified_lag_"


def run(w,out,ongoing=False):
    def command(module,*args):
        return [PYTHON,"-u","-m",PREFIX+module,*map(str,args)]
    subprocess.run(command("native","prepare",w,out),check=True)
    logs=out/"logs"
    logs.mkdir(exist_ok=True)
    # Jobs can be resumed from sealed receipts; externally started native/source
    # fits are attached by their original device and never launched a second time.
    tasks=[]
    for domain in ("PSM","SWAT"):
        for mode in ("U","F"):
            path=out/domain/("native" if mode=="U" else "F_native_full_normal_block")/"receipt.json"
            tasks.append((f"native_{mode}_{domain}",path,None,
                          command("native",mode,w,out,"--domain",domain)))
    full=out/"source/unified/receipt.json"
    tasks.append(("unified_source",full,None,command("source",w,out)))
    # Small role panels and native reads can run as soon as their own parent exists.
    for arm,roles in (("unified",("scale","replay","PSM","SWAT")),("initial",("scale","PSM","SWAT"))):
        for role in roles:
            parts={"scale":1,"replay":3,"PSM":8,"SWAT":32}[role]
            for i in range(parts):
                tasks.append((f"feature_{arm}_{role}_{i}",out/"features"/arm/role/f"{i}.json",
                              full if arm=="unified" else None,command("features",w,out,arm,role,i,parts)))
    for domain in ("PSM","SWAT"):
        for mode in ("U","F"):
            parent=out/domain/("native" if mode=="U" else "F_native_full_normal_block")/"receipt.json"
            parts=6 if domain=="PSM" else 24
            for i in range(parts):
                tasks.append((f"score_{mode}_{domain}_{i}",
                    out/"native_readout"/mode/"scores/F"/domain/"native"/f"{i}.json",parent,
                    command("native","score",w,out,"--domain",domain,"--mode",mode,"--part",i,"--parts",parts)))
    tasks.append(("mechanism",out/"probe/receipt.json",full,command("probe",w,out)))
    failures=[]
    active=set()
    mutex=threading.Lock()
    # Manual kickoff at the beginning of the development session.
    wait_for={0:[out/"PSM/native/receipt.json"],1:[out/"SWAT/native/receipt.json"],
              2:[out/"PSM/F_native_full_normal_block/receipt.json"],3:[full]} if ongoing else {}
    if ongoing:
        tasks=[t for t in tasks if t[0]!="unified_source" and
               not (t[0].startswith("native_U_") or t[0].startswith("native_F_"))]
    def worker(gpu):
        for parent in wait_for.get(gpu,[]):
            while not parent.exists():
                time.sleep(5)
        while True:
            with mutex:
                tasks[:]=[j for j in tasks if not j[1].is_file()]
                task=next((j for j in tasks if j[2] is None or j[2].exists()),None)
                if task:
                    tasks.remove(task)
                    name,path,dep,argv=task
                    active.add(name)
                elif not tasks or not active:
                    return
            if not task:
                time.sleep(3)
                continue
            tick=time.monotonic()
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
            with (logs/(name+".log")).open("ab") as log:
                code=subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            with mutex:
                active.remove(name)
                if code or not path.exists():
                    failures.append(name)
                with (out/"job_times.jsonl").open("a") as handle:
                    print(json.dumps(dict(job=name,device=gpu,seconds=time.monotonic()-tick,code=code)),file=handle)
                print("DONE" if code==0 else "FAILED",name,gpu,flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker,range(4)))
    if failures or tasks:
        raise RuntimeError(f"Failed {failures}; outstanding {[j[0] for j in tasks]}")
    subprocess.run(command("eval",w,out),check=True,
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--attach",action="store_true")
    a=parser.parse_args()
    run(a.workspace.resolve(),a.out.resolve(),a.attach)
