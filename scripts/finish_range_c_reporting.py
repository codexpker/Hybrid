"""Finish complete-cohort tables on the training server without desktop residency."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pandas as pd

BASE=Path(__file__).resolve().parents[1]
WORK=BASE/"docs/experiments/lag_masked/range_restoration/paper_completion"


def finish(results):
    incoming=results/"entity.csv"
    last=None
    while True:
        frame=pd.read_csv(incoming)
        project=frame[(frame.axis=="original") & frame.arm.isin(["A","C"]) & frame["mode"].isin(["N","scratch_N","F","scratch_F","normal_support"])]
        unique=project.drop_duplicates(["task","arm","mode","seed"])
        ext=frame[frame["mode"]=="target_normal"].drop_duplicates(["task","arm","seed"])
        normal=unique["mode"].isin(["N","scratch_N"])
        counts=int(normal.sum()),int((~normal).sum()),len(ext)
        if counts!=last:
            print(time.strftime("%F %T"),counts,flush=True)
            last=counts
        if counts==(360,156,90):
            break
        time.sleep(60)
    inventory=subprocess.run([sys.executable,"-m","hybrid_tsad.lag_masked.range_paper_inventory"],
                             check=True,text=True,capture_output=True)
    print(inventory.stdout,flush=True)
    for source in (incoming,results/"asset_inventory.csv"):
        shutil.copy2(source,WORK/source.name)
    subprocess.run([sys.executable,str(BASE/"scripts/range_c_paper_status.py"),"--require-complete"],check=True)
    subprocess.run([sys.executable,str(BASE/"scripts/range_c_left_tables.py")],check=True)
    subprocess.run([sys.executable,str(BASE/"scripts/range_c_main_tables.py"),str(WORK/"tables")],check=True)
    subprocess.run([sys.executable,str(BASE/"scripts/range_c_paper_judgment.py")],check=True)
    summary=subprocess.check_output([sys.executable,"-m","hybrid_tsad.lag_masked.range_paper_progress"],text=True)
    (WORK/"progress.json").write_text(summary,encoding="utf-8")
    (results/"reporting.complete.json").write_text(json.dumps(dict(
        target_normal=360,fixed_support=156,external=90,
        publication_directory=str(WORK),labels_used_for_selection=False),indent=2)+"\n")
    print("Complete registered matrix and publication tables verified",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results",type=Path)
    finish(cli.parse_args().results.resolve())
