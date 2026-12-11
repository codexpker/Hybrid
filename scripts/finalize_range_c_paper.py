"""Collect the complete registered matrix and rebuild the paper after the last bank seals."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
WORK=Path("docs/experiments/lag_masked/range_restoration/paper_completion")
DRAFT=Path("manuscript/next_generation_20261115")
DOC=DRAFT/"lag_aligned_frft_unified_review.pdf"
REMOTE_ROOT="/home/a312/tsad_research/results/lag_masked_range_paper_v1"


def command(args):
    return subprocess.check_output(args,cwd=ROOT,text=True,encoding="utf-8",errors="replace").strip()


def run(args):
    subprocess.run(args,cwd=ROOT,check=True)


def sync(host, expected, publish):
    # Keep intermediate transfers away from manuscript inputs and other research assets.
    temp=ROOT/"tmp"/("unified_final_"+expected[:12])
    temp.mkdir(exist_ok=True,parents=True)
    snapshot=temp/"incoming.csv"
    last=None
    while True:
        try:
            run(["scp","-q","-o","BatchMode=yes","-o","ConnectTimeout=15",
                 host+":"+REMOTE_ROOT+"/entity.csv",str(snapshot)])
        except subprocess.CalledProcessError:
            time.sleep(60)
            continue
        x=pd.read_csv(snapshot)
        keys=["arm","task","seed","mode"]
        stage=x[x.axis=="original"].drop_duplicates(keys)
        normal=stage[stage["mode"].isin(["N","scratch_N"])]
        few=stage[stage["mode"].isin(["F","scratch_F","normal_support"])]
        ext=x[x["mode"]=="target_normal"].drop_duplicates(keys)
        count=(len(normal),len(few),len(ext))
        if count!=last:
            print(time.strftime("%Y-%m-%d %H:%M:%S"),"sealed metrics",count,flush=True)
            last=count
        if count==(360,156,90):
            break
        time.sleep(60)
    if command(["git","rev-parse","HEAD"])!=expected or command(["git","diff","--name-only"]) or command(["git","diff","--cached","--name-only"]):
        raise RuntimeError("Worktree changed during the queue; complete snapshot retained at "+str(snapshot))
    if publish:
        ref=command(["git","ls-remote","origin","refs/heads/codex/latest"]).split()[0]
        if ref!=expected:
            raise RuntimeError("Remote advanced; complete snapshot retained at "+str(snapshot))
    shutil.copy2(snapshot,ROOT/WORK/"entity.csv")
    remote_command="cd /home/a312/tsad_research && OMP_NUM_THREADS=1 PYTHONPATH=tmp/native_fraction/src /home/a312/miniconda3/envs/pytorch/bin/python -m hybrid_tsad.lag_masked.range_paper_inventory"
    run(["ssh","-o","BatchMode=yes",host,remote_command])
    run(["scp","-q",host+":"+REMOTE_ROOT+"/asset_inventory.csv",str(ROOT/WORK/"asset_inventory.csv")])
    run([sys.executable,"-X","utf8","scripts/range_c_paper_status.py","--require-complete"])
    run([sys.executable,"-X","utf8","scripts/range_c_left_tables.py"])
    run([sys.executable,"-X","utf8","scripts/range_c_main_tables.py",str(WORK/"tables"),"--pdf"])
    run([sys.executable,"-X","utf8","scripts/range_c_paper_judgment.py"])
    run([sys.executable,"-X","utf8","scripts/build_range_c_review.py","--refresh-source","--pdf","--output",str(temp)])
    shutil.copy2(temp/"range_c_review.pdf",ROOT/DOC)
    # Include the final measured cost of the project queue.
    progress=command(["ssh","-o","BatchMode=yes",host,
        "cd /home/a312/tsad_research && PYTHONPATH=tmp/native_fraction/src /home/a312/miniconda3/envs/pytorch/bin/python -m hybrid_tsad.lag_masked.range_paper_progress"])
    (ROOT/WORK/"progress.json").write_text(progress+"\n",encoding="utf-8")
    schedule=ROOT/"docs/research_scope.md"
    text=schedule.read_text(encoding="utf-8")
    before="目标单独正常训练和少事件重复按预登记矩阵继续。"
    after="目标单独正常训练、少事件重复与外部比较全部取得同轴评分。固定支持事件下的配对差与设备集中度见当期结果。"
    schedule.write_text(text.replace(before,after),encoding="utf-8")
    if publish:
        run(["git","add","--sparse","--",str(WORK),str(DRAFT/"draft.md"),str(DRAFT/"figures/range_c_architecture.svg"),"docs/research_scope.md"])
        run(["git","add","--sparse","-f","--",str(WORK/"tables/main_tables.pdf"),str(DOC)])
        run(["git","diff","--cached","--check"])
        run(["git","commit","-m","Complete matched target-only and fixed-event training matrices for range C"])
        run(["git","push","origin","HEAD:refs/heads/codex/latest"])
        assert command(["git","ls-remote","origin","refs/heads/codex/latest"]).split()[0]==command(["git","rev-parse","HEAD"])
    print("Verified complete collection",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--host",required=True)
    cli.add_argument("--expected-head",required=True)
    cli.add_argument("--publish",action="store_true")
    cfg=cli.parse_args()
    sync(cfg.host,cfg.expected_head,cfg.publish)
