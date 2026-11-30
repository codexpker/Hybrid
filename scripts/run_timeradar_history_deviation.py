"""Four-lane source training and one-pass extraction of frozen deviation features."""
import argparse
from pathlib import Path
import sys
from run_timeradar_history_source_budget import run_jobs


def run(w, out):
    jobs=[("fit", arm, "source", 0, 1) for arm in ("full","null")]
    for arm in ("full","null","copy","initial"):
        tasks={"scale":1,"PSM":4,"SWAT":24}
        if arm in ("full","null"):
            tasks.update(replay=3,PSM_U=2,SWAT_U=3)
        if arm!="copy":
            tasks.update(PSM_F=1,SWAT_F=1)
        for task,parts in tasks.items():
            jobs.extend(("extract",arm,task,i,parts) for i in range(parts))
    def ready(job):
        action,arm,*_=job
        if action=="fit":
            return True
        if not all((out/"source"/a/"first_update.json").exists() for a in ("full","null")):
            return False
        return arm in ("copy","initial") or (out/"source"/arm/"receipt.json").exists()
    def command(job):
        action,arm,task,part,parts=job
        return [sys.executable,"-u","-m","hybrid_tsad.timeradar_history_deviation",action,
                str(w),str(out),arm,"--task",task,"--part",str(part),"--parts",str(parts)]
    run_jobs(w,out,jobs,ready,command)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("workspace",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.workspace.resolve(),a.out.resolve())
