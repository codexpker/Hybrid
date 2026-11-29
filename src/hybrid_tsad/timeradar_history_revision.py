"""Prepare and evaluate the fixed decoder-only ranking-gradient F revision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import platform
from pathlib import Path
import time

import numpy as np
import torch

from .left_decoder_context_metrics import AUTHOR
from .left_smd_reliability_eval import ranked
from .native_v_conditioning import sha
from .timeradar_history_paper import PAPER, REVISED_F, f_checkpoint, read
from .timeradar_history_paper_metrics import DUAL, aggregate, shard_bank, truth
from .timeradar_history_smd import METRICS, array_hash
from .trajectory_evaluation import load_author_metric, save_rows
from .trajectory_experiment import dump


BASELINE_SHA = "2eda9604c04bef4748d41edb09c859596bc80a66"
HISTORY, OFFICIAL = REVISED_F
CONTRASTS = {
    HISTORY: ("history_F","native_F","history_Z","normal_only_F",OFFICIAL),
    OFFICIAL: ("no_project_source_F","native_F"),
}


def prepare(w,out):
    previous=(w/PAPER).resolve()
    contract=read(previous/"paper_contract.json")
    assert (previous/"COMPLETE").is_file() and len(contract["tasks"])==12
    out.mkdir(exist_ok=False,parents=True)
    (out/"logs").mkdir()
    for task in contract["tasks"]:
        (out/task).mkdir()
        item=previous/task/"F_support_full_normal_block"
        assert (item/"inputs.npz").is_file()
        (out/task/item.name).symlink_to(item.resolve(),target_is_directory=True)
    dump(out/"paper_contract.json",dict(tasks=contract["tasks"],arms=REVISED_F,step=240,
         previous_contract_sha256=sha(previous/"paper_contract.json"),
         previous_query_metrics_sha256=sha(previous/"F_entity.csv"),baseline_commit=BASELINE_SHA))
    dump(out/"environment.json",dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda))


def archived_rows(w,d,contract):
    path=w/PAPER/"F_entity.csv"
    assert sha(path)==contract["previous_query_metrics_sha256"]
    with path.open() as stream:
        rows=[r for r in csv.DictReader(stream) if r["task"]==d]
    assert {r["method"] for r in rows}=={
        "native_Z","history_Z","native_U","joint_U","frozen_U","history_F",
        "no_project_source_F","native_F", *({"normal_only_F"} if d in DUAL else set())}
    for r in rows:
        r["seed"],r["start"],r["stop"],r["points"],r["positives"]=(int(r[k]) for k in
            ("seed","start","stop","points","positives"))
        for k in METRICS:
            r[k]=float(r[k]) if r[k] else None
    return rows


def measure(args):
    w,out,d,contract=args
    existing=archived_rows(w,d,contract)
    baseline={r["method"]:r for r in existing}
    axes={(r["start"],r["stop"]) for r in existing}
    lo,hi=axes.pop()
    assert not axes
    reference=baseline["history_F"]
    axis=np.arange(lo,hi)
    y=truth(w,d)[axis]
    assert len(y)==reference["points"] and y.sum()==reference["positives"]
    scorer=load_author_metric(w/AUTHOR)
    rows=[]
    for method in REVISED_F:
        index,score,digest=shard_bank(out,d,method,"F")
        np.testing.assert_array_equal(index,axis)
        metrics,error=ranked(y,score,scorer)
        rows.append(dict(panel="F",dataset=reference["dataset"],task=d,method=method,seed=2025,
                         start=lo,stop=hi,points=len(y),positives=int(y.sum()),
                         bank_sha256=digest,independent_AP_ROC_error=error,**metrics))
    readings={**baseline,**{r["method"]:r for r in rows}}
    pairs=[]
    for method,refs in CONTRASTS.items():
        for ref in refs:
            if ref not in readings:
                continue
            a,b=readings[method],readings[ref]
            pairs.append(dict(panel="F",dataset=a["dataset"],task=d,method=method,reference=ref,
                              **{k:a[k]-b[k] if a[k] is not None and b[k] is not None else None
                                 for k in METRICS}))
    print("EVALUATED",d,flush=True)
    return existing+rows,pairs


def manifests(w,out,tasks):
    fits,checks,shards=[],[],[]
    for task in tasks:
        for method,(_,initial,_) in REVISED_F.items():
            checkpoint=f_checkpoint(out,task,method)
            r=read(checkpoint.with_name("receipt.json"))
            assert r["steps"]==240 and r["rank_decoder_only"] and r["initial"]==initial
            assert r["active_history"] and r["sha256"]==sha(checkpoint)
            assert r["copy_windows"]==7680 and r["positive_windows"]==r["negative_windows"]==3600
            baseline=f_checkpoint(w/PAPER,task,method.removeprefix("revised_"))
            old=read(baseline.with_name("receipt.json"))
            assert all(r[key]==old[key] for key in ("scale","source","official_parent",
                       "support_plan","support_values","trainable_parameters"))
            first=read(checkpoint.with_name("curve.json"))[0]
            previous_first=read(baseline.with_name("curve.json"))[0]
            np.testing.assert_allclose([first["copy"],first["pair"]],
                                       [previous_first["copy"],previous_first["pair"]],
                                       rtol=1e-6,atol=1e-7)
            fits.append(dict(task=task,method=method,path=str(checkpoint.relative_to(out)),
                             first_copy=first["copy"],first_pair=first["pair"],
                             original_first_copy=previous_first["copy"],
                             original_first_pair=previous_first["pair"],**r))
            for step in (1,2):
                check=read(checkpoint.with_name(f"gradient_step_{step}.json"))
                assert check["copy_gradient_preserved_bitwise"] and check["decoder_pair_norm"]>0
                assert check["history_pair_direct_norm"]==check["interaction_pair_direct_norm"]==0
                if step==2:
                    assert check["history_copy_norm"]>0 and check["interaction_copy_norm"]>0
                checks.append(dict(task=task,method=method,**check))
            archived=w/PAPER/"scores/F"/task/method.removeprefix("revised_")
            for path in sorted((out/"scores/F"/task/method).glob("*.json")):
                meta=read(path)
                previous=read(archived/path.name)
                assert all(meta[k]==previous[k] for k in ("numeric_input_sha256","start","stop","points"))
                assert meta["checkpoint_sha256"]==r["sha256"]
                bank=path.with_suffix(".npz")
                assert sha(bank)==meta["score_sha256"]
                with np.load(bank) as z:
                    footprint=array_hash(np.column_stack((z["history_start"],z["current_start"],z["index"]+1)))
                shards.append(dict(task=task,method=method,footprint_sha256=footprint,
                                   path=str(bank.relative_to(out)),**meta))
    assert len(fits)==24 and len(checks)==48 and len(shards)==56
    save_rows(out/"training_manifest.csv",fits)
    save_rows(out/"gradient_checks.csv",checks)
    save_rows(out/"score_manifest.csv",shards)
    return fits,shards


def evaluate(w,out,workers):
    tick=time.monotonic()
    assert read(out/"queue_status.json")["complete"]
    contract=read(out/"paper_contract.json")
    tasks=contract["tasks"]
    fits,shards=manifests(w,out,tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outputs=list(pool.map(measure,((w,out,d,contract) for d in tasks)))
    rows=[r for panel,_ in outputs for r in panel]
    pairs=[r for _,panel in outputs for r in panel]
    assert len(rows)==122
    absolute,differences=aggregate(rows,pairs)
    for name,values in (("entity",rows),("entity_pairs",pairs),("summary",absolute),
                        ("difference_summary",differences)):
        save_rows(out/f"{name}.csv",values)
    errors=[r["independent_AP_ROC_error"] for r in rows if r["method"] in REVISED_F]
    dump(out/"metric_review.json",dict(new_rows=len(errors),reused_rows=len(rows)-len(errors),
         independent_AP_ROC_max_error=max(e for e in errors if e is not None),
         VUS="fixed LEFT evaluator",seconds=time.monotonic()-tick))
    dump(out/"cost.json",dict(training_seconds=sum(r["seconds"] for r in fits),
         training_peak_bytes=max(r["peak_bytes"] for r in fits),
         scoring_seconds=sum(r["seconds"] for r in shards),
         scoring_peak_bytes=max(r["peak_bytes"] for r in shards),
         score_points=sum(r["points"] for r in shards),
         queue_elapsed_seconds=(out/"queue_status.json").stat().st_mtime-(out/"paper_contract.json").stat().st_mtime,
         diagnostic_costs={f.stem:read(f) for f in sorted(out.glob("diagnostic_cost_*.json"))}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","evaluate"))
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.workspace,a.output)
    else:
        evaluate(a.workspace,a.output,a.workers)
