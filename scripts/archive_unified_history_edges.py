"""Publish the revision's measurements and private asset identities, excluding numerical input banks."""
import argparse
import csv
import json
from pathlib import Path
import shutil

from archive_unified_lag import digest, read, write_csv


def archive(old,root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    old_cost=read(old/"published/cost.json")["gpu_stage_accounted_hours"]
    shared=("metrics.csv","paired.csv","bank_manifest.csv","binding.json","edge_check.json","simulation_plan.json","evaluation.json")
    for name in shared:
        shutil.copyfile(root/name,dest/name)
    for folder in ("source/unified","diagnostics"):
        target=dest/folder
        target.mkdir(parents=True,exist_ok=True)
        for p in (root/folder).iterdir():
            if p.suffix in (".json",".csv"):
                shutil.copyfile(p,target/p.name)
    source=read(root/"source/unified/receipt.json")
    assert digest(root/"source/unified/selected.pt")==source["sha256"]
    for r in csv.DictReader((root/"bank_manifest.csv").open()):
        assert digest(root/r["path"])==r["sha256"]
    assert source["plan"]==read(old/"source/unified/receipt.json")["plan"]
    assets=[]
    for p in sorted((root/"features").glob("*/*/*.json")):
        r=read(p)
        file=p.with_suffix(".npz")
        assert digest(file)==r["sha256"]
        assets.append(dict(path=str(file.relative_to(root)),**r))
    write_csv(dest/"features.csv",assets)
    states=[]
    for p in sorted((root/"adapt").glob("*/*/*/receipt.json")):
        r=read(p)
        file=p.with_name("tolerance.npz")
        assert digest(file)==r["sha256"]
        states.append(dict(path=str(file.relative_to(root)),sha256=r["sha256"],steps=r["steps"],
                      seconds=r["seconds"],delta_l2=r["delta_l2"]))
    write_csv(dest/"tolerances.csv",states)
    work=[json.loads(line) for line in (root/"jobs.jsonl").read_text().splitlines()]
    write_csv(dest/"jobs.csv",work)
    total=sum(r["seconds"] for r in work if str(r["gpu"])!="")/3600
    failures=sum(r["seconds"] for r in work if str(r["gpu"])!="" and r["code"])/3600
    cost=dict(prior_A40_hours=old_cost,incremental_A40_process_hours=total,failed_included_hours=failures,
              cumulative_A40_process_hours=total+old_cost,registered_hours=24,
              native_source_and_UF_new_gpu_hours=0,
              full_source_success_process_seconds=sum(r["seconds"] for r in work if r["job"]=="source" and not r["code"]),
              fixed_probe_and_feature_process_seconds=sum(r["seconds"] for r in work if r["job"].startswith("fixed_")),
              refit_feature_process_seconds=sum(r["seconds"] for r in work if r["job"].startswith("feature_")),
              max_reported_allocated_bytes=max([source["peak_bytes"]]+[r["peak_bytes"] for r in assets]),
              evaluator_cpu_elapsed_seconds=read(root/"evaluation.json")["seconds"],
              extra_cpu_analysis_elapsed_seconds=sum(read(p)["cpu_wall_seconds"] for p in (root/"diagnostics").glob("analysis_*.json")),
              target_adaptation_cpu_seconds=sum(s["seconds"] for s in states))
    (dest/"cost.json").write_text(json.dumps(cost,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("old","root","destination"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    archive(a.old,a.root,a.destination)
