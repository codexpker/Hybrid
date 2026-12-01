"""Export shareable measurements and hashes; arrays and checkpoints stay in the workspace."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_csv(path,rows):
    with path.open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def archive(root,published):
    published.mkdir(parents=True,exist_ok=True)
    for name in ("binding.json","math_check.json","metrics.csv","paired.csv","evaluation.json",
                 "bank_manifest.csv","probe/summary.csv","probe/points.csv","probe/receipt.json","probe/path_check.json"):
        path=published/name
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/name,path)
    sources=[]
    for arm in ("native","unified"):
        directory=root/"source"/arm
        dest=published/"source"/arm
        dest.mkdir(parents=True,exist_ok=True)
        for f in directory.glob("*.json"):
            shutil.copyfile(f,dest/f.name)
        meta=read(directory/"receipt.json")
        assert meta["sha256"]==digest(directory/"selected.pt")
        sources.append(dict(arm=arm,selected=meta["selected_step"],source_updates=meta["steps"],
             parent=meta["parent"],checkpoint_sha256=meta["sha256"],seconds=meta["seconds"],
             newly_fitted=arm=="unified",private_path=str((directory/"selected.pt").relative_to(root))))
    write_csv(published/"sources.csv",sources)
    targets=[]
    for d in ("PSM","SWAT"):
        for mode,folder in (("U","native"),("F","F_native_full_normal_block")):
            path=root/d/folder
            r=read(path/"receipt.json")
            assert digest(path/"selected.pt")==r["sha256"]
            targets.append(dict(domain=d,arm="native",mode=mode,steps=r["steps"],sha256=r["sha256"],
                                seconds=r["seconds"],peak_bytes=r["peak_bytes"],private_path=str(path.relative_to(root))))
        for arm,mode in (("unified","F"),("unified","U"),("unified","normal"),("initial","F")):
            path=root/"adapt"/d/arm/mode
            r=read(path/"receipt.json")
            assert digest(path/"tolerance.npz")==r["sha256"]
            targets.append(dict(domain=d,arm=arm,mode=mode,steps=r["steps"],sha256=r["sha256"],
                seconds=r["seconds"],delta_l2=r["delta_l2"],private_path=str(path.relative_to(root))))
    write_csv(published/"targets.csv",targets)
    features=[]
    for p in sorted((root/"features").glob("*/*/*.json")):
        r=read(p)
        assert r["sha256"]==digest(p.with_suffix(".npz"))
        features.append(dict(path=str(p.with_suffix(".npz").relative_to(root)),**r))
    write_csv(published/"features.csv",features)
    work=[json.loads(line) for line in (root/"job_times.jsonl").read_text().splitlines()]
    failures=[r for r in work if r["code"]]
    scheduled=sum(r["seconds"] for r in work)
    counted={r["job"] for r in work}
    prelaunched=(sources[1]["seconds"] if "unified_source" not in counted else 0)+sum(
        r["seconds"] for r in targets if r["arm"]=="native" and
        f"native_{r['mode']}_{r['domain']}" not in counted)
    cost=dict(candidate_source_seconds=sources[1]["seconds"],
              native_source_reused_historical_seconds=sources[0]["seconds"],
              native_UF_new_training_seconds=sum(r["seconds"] for r in targets if r["arm"]=="native"),
              candidate_UF_cpu_seconds=sum(r["seconds"] for r in targets if r["arm"]!="native"),
              feature_windows=sum(r["points"] for r in features),
              feature_job_process_seconds=sum(r["seconds"] for r in work if r["job"].startswith("feature_")),
              native_score_job_process_seconds=sum(r["seconds"] for r in work if r["job"].startswith("score_")),
              probe_job_process_seconds=sum(r["seconds"] for r in work if r["job"]=="mechanism"),
              gpu_stage_accounted_hours=(scheduled+prelaunched)/3600,failed_job_seconds=sum(r["seconds"] for r in failures),
              accounting="Queue process durations include loader/startup/writes. Attached fits use learner receipt durations; initial Python startup before those timers is unmeasured. CPU tolerance-fit receipts include any fits run during feature extraction. Final evaluator time includes only fits still needed at its start, plus bank sealing and metrics.",
              peak_allocated_bytes=max([read(root/"source/unified/receipt.json")["peak_bytes"]]+
                    [r.get("peak_bytes",0) for r in targets+features]),
              evaluator_cpu_stage_elapsed_seconds=read(root/"evaluation.json")["seconds"])
    (published/"cost.json").write_text(json.dumps(cost,indent=2)+"\n")
    write_csv(published/"job_times.csv",work)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("published",type=Path)
    a=p.parse_args()
    archive(a.root,a.published)
