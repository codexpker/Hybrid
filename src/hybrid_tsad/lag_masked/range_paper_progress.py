"""Project remaining fixed-queue time from completed receipts, without reading labels."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

from .range_paper_train import ROOT, PaperRun, jobs
from .range_restoration import read


def snapshot():
    windows={}
    import csv
    with Path("results/lag_masked_range_confirmation_v1/axis_registry.csv").open() as f:
        for r in csv.DictReader(f):
            windows[r["task"],r["panel"]] = (int(r["start"]),int(r["stop"]))
    times,rate=defaultdict(list),defaultdict(list)
    counts=defaultdict(int)
    tracked=[]
    for i,(task,seed,arm,mode) in enumerate(jobs()):
        run=PaperRun(seed)
        model=run.endpoint(arm,mode,task)/"done.json"
        bank=run.bank(arm,task,mode)/"receipt.json"
        normal=mode in ("N","scratch_N")
        phases=["public","query"] if normal else ["query"]
        n=max(windows[task,p][1] for p in phases)-min(windows[task,p][0] for p in phases)
        family="N" if normal else mode
        if model.exists():
            wall=read(model)["seconds"]
            times[arm,family].append(wall)
            counts["trained"]+=1
        if bank.exists():
            rate[arm].append(read(bank)["seconds"]/n)
            counts["N_banks" if normal else "support_banks"]+=1
        tracked.append((i%4,arm,family,n,model.exists(),bank.exists()))
    remaining=[0.]*4
    for worker,arm,family,n,trained,sealed in tracked:
        if not trained:
            sample=times[arm,family] or [v for (a,_),vv in times.items() if a==arm for v in vv]
            if sample:
                remaining[worker]+=median(sample)
        if not sealed and rate[arm]:
            remaining[worker]+=n*median(rate[arm])
    external=list((ROOT/"external").glob("*/*/receipt.json"))
    start=min(p.stat().st_mtime for p in (ROOT/"logs").glob("worker_*.pid"))
    now=datetime.now(timezone.utc)
    return dict(utc=now.isoformat(),elapsed_wall_hours=(now.timestamp()-start)/3600,
                planned_models=516,**counts,external_banks=len(external),planned_external=90,
                measured_training_process_hours=sum(sum(v) for v in times.values())/3600,
                measured_core_scoring_process_hours=sum(read(p)["seconds"] for p in (ROOT/"banks").glob("*/*/*/*/receipt.json"))/3600,
                median_training_seconds={f"{a}_{m}":median(v) for (a,m),v in times.items() if v},
                median_scoring_seconds_per_window={a:median(v) for a,v in rate.items()},
                estimated_remaining_wall_hours=max(remaining)/3600,
                estimate_basis="Static four-way queue. Median observed fit time per arm/stage and scoring time per window per arm. Includes ongoing jobs at full predicted duration. Extrapolation to SMD throughput is provisional.")

if __name__=="__main__":
    print(json.dumps(snapshot(),indent=2))
