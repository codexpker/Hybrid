"""Run the one past-selected cross-edge revision, reusing only verified native controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from hybrid_tsad.timeradar_history_paper import read
from hybrid_tsad.trajectory_experiment import dump
from hybrid_tsad.unified_lag_native import prepare
from hybrid_tsad.unified_lag_edge_probe import specification


def run(w,old,out):
    if old==out or old in out.parents or out in old.parents:
        raise ValueError("Use a separate revision output directory")
    existing=out/"binding.json"
    if existing.exists() and read(existing).get("cross_selection")!="past_strength_stability":
        raise ValueError("Output belongs to a different readout")
    prepare(w,out)
    b=read(out/"binding.json")
    for k in b:
        assert read(old/"binding.json")[k]==b[k]
    dump(out/"binding.json",dict(**b,cross_selection="past_strength_stability"))
    dump(out/"simulation_plan.json",specification())
    for place in ("native_readout","PSM/native","PSM/F_native_full_normal_block","SWAT/native","SWAT/F_native_full_normal_block"):
        target=old/place
        assert target.is_dir()
        link=out/place
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
        assert link.resolve()==target.resolve()
    logs=out/"logs"
    logs.mkdir(exist_ok=True)
    def job(gpu,name,module,args,marker):
        if (out/marker).exists():
            return
        tic=time.monotonic()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
        with (logs/(name+".log")).open("a") as log:
            code=subprocess.run([sys.executable,"-u","-m","hybrid_tsad.unified_lag_"+module,*map(str,args)],
                                env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        with (out/"jobs.jsonl").open("a") as stream:
            print(json.dumps(dict(job=name,gpu=gpu,seconds=time.monotonic()-tic,code=code)),file=stream)
        if code or not (out/marker).exists():
            raise RuntimeError(f"See {logs/(name+'.log')}")
    job(0,"fixed_probe","edge_probe",[w,out,old,"fixed"],"diagnostics/probe_fixed.csv")
    with ThreadPoolExecutor(4) as pool:
        source=pool.submit(job,0,"source","source",[w,out],"source/unified/receipt.json")
        # The official-start features reuse their identical V. The old fitted
        # state gets a readout-only comparison on the same public and QUERY axes.
        def frozen_reads(g, queue):
            for arm,d in queue:
                job(g,f"fixed_{arm}_{d}","edge_cached",[w,out,old,arm,d],f"features/{arm}/{d}/0.json")
        controls=[pool.submit(frozen_reads,g,q) for g,q in (
            (1,[("initial","PSM"),("fixed","PSM")]),(2,[("initial","SWAT"),("initial","scale")]),
            (3,[("fixed","SWAT")]))]
        source.result()
        for task in controls:
            task.result()
    jobs=[("probe","edge_probe",[w,out,old,"refit"],"diagnostics/probe_refit.csv")]
    for role,parts in (("scale",1),("replay",3),("PSM",8),("SWAT",32)):
        for i in range(parts):
            jobs.append((f"feature_{role}_{i}","features",[w,out,"unified",role,i,parts],
                         f"features/unified/{role}/{i}.json"))
    def worker(gpu):
        for args in jobs[gpu::4]:
            job(gpu,*args)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker,range(4)))
    job("", "evaluation","eval",[w,out],"evaluation.json")
    for stage in ("old","fixed","refit"):
        job("", "analysis_"+stage,"edge_analysis",[w,old,out,stage],f"diagnostics/analysis_{stage}.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("workspace","original","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    run(*(v.resolve() for v in (a.workspace,a.original,a.out)))
