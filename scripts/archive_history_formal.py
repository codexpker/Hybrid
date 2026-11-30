"""Export numerical receipts and identities while keeping model and numerical banks private."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def read(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def rows(path,data):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        writer.writeheader()
        writer.writerows(data)


def collect(w,out,dest,log):
    dest.mkdir(parents=True,exist_ok=True)
    for name in ("entity.csv","bank_manifest.csv","calibration.csv","evaluation.json","weak_points.csv",
                 "weak_summary.csv","weak_cost.json","queue_status.json"):
        shutil.copyfile(out/name,dest/name)
    binding=read(out/"binding.json")
    eligibility=[]
    for key,ent in binding.pop("entities").items():
        eligibility.append(dict(entity=key,eligible=ent["eligible"],positive_label_points=ent.get("positive_points"),
            normal_label_points=ent.get("normal_points"),events=int(ent["eligible"]) if ent["eligible"] else None,
            numerical_input_sha256=ent["numeric_sha256"],target_plan=ent["plan_sha256"],
            support_plan=ent.get("support_plan"),support_inputs=ent.get("support_inputs"),
            F_status="evaluated" if ent["eligible"] else "NA: insufficient support under frozen eligibility",
            query_start=ent["query"][0],query_stop=ent["query"][1]))
    rows(dest/"eligibility.csv",eligibility)
    (dest/"fold.json").write_text(json.dumps(binding,indent=2)+"\n")
    features=[]
    for p in sorted(out.glob("tep_*/features/*/*/*.json")):
        receipt=read(p)
        features.append(dict(path=str(p.with_suffix(".npz").relative_to(out)),**receipt))
    rows(dest/"features.csv",features)
    fits=[]; checks=[]; epochs=[]
    for p in sorted(out.glob("tep_*/source/*/receipt.json")):
        fold=p.relative_to(out).parts[0]
        r=read(p)
        assert r["sha256"]==digest(p.with_name("selected.pt"))
        sel=read(p.with_name("select.json"))
        assert r["selected_step"]==min(sel,key=lambda t:(t["copy"],t["step"]))["step"]
        fits.append(dict(fold=fold,**r))
        checks.append(dict(fold=fold,arm=r["arm"],**read(p.with_name("first_update.json"))))
        epochs.extend(dict(fold=fold,arm=r["arm"],**s) for s in sel)
    rows(dest/"source.csv",fits);rows(dest/"source_select.csv",epochs)
    (dest/"first_updates.json").write_text(json.dumps(checks,indent=2)+"\n")
    endpoints=[]
    for p in sorted((out/"adapt").glob("*/*/*/receipt.json")):
        entity,arm,stage,_=p.relative_to(out/"adapt").parts
        r=read(p)
        assert digest(p.with_name("metric.npz"))==r["sha256"] and r["steps"]==(2000 if stage=="U" else 240)
        r.pop("curve")
        endpoints.append(dict(entity=entity,arm=arm,stage=stage,**r))
    rows(dest/"adaptation.csv",endpoints)
    with (out/"bank_manifest.csv").open() as f:
        banks=list(csv.DictReader(f))
    for b in banks:
        assert digest(out/b["path"])==b["sha256"]
    start=int(subprocess.check_output(["stat","-c","%W",str(log/"run.log")]))
    assert start>0
    wall=(out/"queue_status.json").stat().st_mtime-start
    weak=read(out/"weak_cost.json")
    gpu_seconds=sum(r["seconds"] for r in features+fits)+weak["seconds"]
    probe_bound=max(weak["seconds"],(out/"weak_cost.json").stat().st_mtime-(out/"queue_status.json").stat().st_mtime)
    cost=dict(source_seconds=sum(r["seconds"] for r in fits),feature_seconds=sum(r["seconds"] for r in features),
        frozen_feature_windows=sum(r["points"] for r in features),shards=len(features),source_fits=len(fits),
        weak_probe_seconds=weak["seconds"],weak_probe_windows=weak["forwards"],
        measured_A40_hours=gpu_seconds/3600,four_lane_wall_seconds=wall,
        allocation_A40_hours_upper_bound=(4*wall+probe_bound)/3600,
        peak_allocated_bytes=max([r["peak_bytes"] for r in features+fits]+[weak["peak_bytes"]]),
        cpu_target_updates_seconds=sum(r["seconds"] for r in endpoints),
        **read(out/"evaluation.json"))
    (dest/"cost.json").write_text(json.dumps(cost,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("workspace","out","dest","log"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    collect(a.workspace,a.out,a.dest,a.log)
