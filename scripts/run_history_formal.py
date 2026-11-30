"""Run the frozen four-lane package after checking its two independent source folds."""
import argparse
import sys
from pathlib import Path

from hybrid_tsad.timeradar_history_formal import bind, read
from run_timeradar_history_source_budget import run_jobs


def run(w,out):
    bind(w,out)
    entities=read(out/"binding.json")["entities"]
    fits=[("fit",fold,arm,"source",0,1) for fold,arms in (
        ("tep_hai",("full","null")),("tep_smd",("self_history","fine_history"))) for arm in arms]
    jobs=list(fits)
    for fold,arms in (("tep_smd",("self_history","fine_history")),("tep_hai",("full","null","copy","initial"))):
        for arm in arms:
            tasks={"scale":1}
            if fold=="tep_smd":
                tasks.update(PSM=4,SWAT=24)
            else:
                tasks.update({k:1 for k,v in entities.items() if arm!="initial" or v["eligible"]})
                if arm in ("full","null"):
                    tasks["replay"]=2
            for task,n in tasks.items():
                jobs.extend(("extract",fold,arm,task,j,n) for j in range(n))
    def ready(job):
        action,fold,arm,_,_,_=job
        return action=="fit" or arm in ("copy","initial") or (out/fold/"source"/arm/"receipt.json").exists()
    def command(job):
        action,*rest=job
        return [sys.executable,"-u","-m","hybrid_tsad.timeradar_history_formal",action,
                str(w),str(out),*map(str,rest)]
    run_jobs(w,out,jobs,ready,command)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.workspace.resolve(),a.output.resolve())
