"""One-off preservation of pre-matching random-F calibration assets, no retraining."""
from pathlib import Path
import json,time
import pandas as pd
from .data import ROOT,write,digest
from .queue import jobs

def run():
    marker=ROOT/"rank_panel_repair_applied.json"
    if marker.exists():
        print(marker.read_text());return
    pause=json.loads((ROOT/"panel_match_pause.json").read_text())
    assert pause["idle_reload"] and not list((ROOT/"queue").glob("*.lock")), "Workers must be idle and stopped"
    root=ROOT.resolve();archive=ROOT/"archives"/"scratch_panel64_20261205";moves=[];metrics=[]
    for j in jobs():
        if j.get("mode",j.get("stage"))!="scratch_F":continue
        src=Path(j["output"]).parent
        if src.exists():
            assert src.resolve().is_relative_to(root)
            dst=archive/src.relative_to(ROOT)
            assert dst.resolve().is_relative_to(root) and not dst.exists()
            if j["kind"]=="score" and (src/"metrics.csv").exists():
                t=pd.read_csv(src/"metrics.csv")
                t["seed"]=j["seed"];t["arm"]=j["arm"];t["task"]=j["task"]
                t["status"]="archived panel64 calibration; not matched formal F"
                t["old_calibration_nominal_per_domain"]=64
                t["original_output"]=j["output"];metrics.append(t)
            dst.parent.mkdir(parents=True,exist_ok=True);src.rename(dst)
            moves.append(dict(original=str(src),archived=str(dst),job=j["id"]))
        for suffix in (".completed.json",".failed.json"):
            p=ROOT/"queue"/(j["id"]+suffix)
            if p.exists():
                dst=archive/"queue"/p.name;dst.parent.mkdir(parents=True,exist_ok=True)
                assert not dst.exists();p.rename(dst)
    if metrics:
        pd.concat(metrics,ignore_index=True).to_csv(ROOT/"published"/"archived_rank_panel64.csv",index=False)
    report=dict(epoch=time.time(),reason="match normal SOURCE FIT calibration panel; no target-result selection",
                old_nominal_per_domain=64,new_nominal_per_domain=128,moves=moves,
                old_weights_and_banks_deleted=False,other_models_or_scores_modified=False)
    write(archive/"relocations.json",report);write(marker,report)
    print(json.dumps(dict(archived_directories=len(moves),rerun="random F only",other_modes_unchanged=True)))

if __name__=="__main__":run()
