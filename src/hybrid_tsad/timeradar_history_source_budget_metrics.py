"""Evaluate the selected long-budget points on the already sealed comparison axes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import time

import numpy as np
import torch

from .left_decoder_context_metrics import AUTHOR
from .left_smd_reliability_eval import ranked
from .native_v_conditioning import sha
from .timeradar_history_experiment import ABLATIONS
from .timeradar_history_paper import PAPER, SMD, read, scoring_input
from .timeradar_history_paper_metrics import DUAL, aggregate, controls, shard_bank, truth
from .timeradar_history_smd import METRICS, array_hash
from .timeradar_history_source_budget import ARMS, BUDGET, PREFIX, references
from .trajectory_evaluation import load_author_metric, save_rows
from .trajectory_experiment import dump


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def old_row(old,domain,task,panel):
    row=dict(old,dataset=domain,task=task,panel=panel,origin="archived")
    for k in ("start","stop","points","positives"):
        row[k]=int(row[k])
    row["seed"]=int(row["seed"]) if row.get("seed") else 0
    for k in METRICS:
        row[k]=float(row[k]) if row[k] else None
    return row


def old_query(w,task,domain):
    if task in DUAL:
        source=csv_rows(w/PAPER/"F_entity.csv")
        return [old_row(dict(r,method=r["method"].removesuffix("_Z")+"_240"),domain,task,"isolated_Z")
                for r in source if r["task"]==task and r["method"] in ("native_Z","history_Z")]
    source=csv_rows(w/SMD/"metrics.csv")
    return [old_row(dict(r,method=r["arm"]+"_240",points=int(r["stop"])-int(r["start"]),seed=2025),
                    domain,task,"isolated_Z") for r in source if r["entity"]==task and r["stage"]=="Z"]


def paired(rows):
    by_arm={r["method"]:r for r in rows}
    r=rows[0]
    common=dict(panel=r["panel"],dataset=r["dataset"],task=r["task"])
    expressions=[
        ("history_240","native_240"),
        ("history_1920","native_1920"),
        ("history_1920","history_240"),
        ("native_1920","native_240"),
        ("history_1920","official"),
        ("history_240","official"),
        ("history_240","self_history_240"),
        ("history_240","fine_history_240"),
        ("history_1920","self_history_1920"),
        ("history_1920","fine_history_1920"),
        ("self_history_1920","self_history_240"),
        ("fine_history_1920","fine_history_240"),
    ]
    result=[]
    for a,b in expressions:
        if a in by_arm and b in by_arm:
            result.append(dict(**common,method=a,reference=b,
                 **{k:by_arm[a][k]-by_arm[b][k] if by_arm[a][k] is not None and by_arm[b][k] is not None
                    else None for k in METRICS}))
    contrast={(r["method"],r["reference"]):r for r in result}
    for other in ("native","self_history","fine_history"):
        long=contrast.get(("history_1920",other+"_1920"))
        short=contrast.get(("history_240",other+"_240"))
        if long and short:
            result.append(dict(**common,method=f"history_minus_{other}_1920",
                 reference=f"history_minus_{other}_240",**{
                     k:long[k]-short[k] if long[k] is not None and short[k] is not None else None
                     for k in METRICS}))
    return result


def evaluate_task(arguments):
    w,out,task,archived,old_ablations=arguments
    domain=task if task in DUAL else "SMD"
    fold="tep_smd" if task in DUAL else "tep_hai"
    arms=ARMS[fold]
    bank={m:shard_bank(out,task,m,"public") for m in arms}
    y=truth(w,task)
    scorer=load_author_metric(w/AUTHOR)
    cache={}
    complete,diffs=[],[]
    for panel in ("public_endpoint","public_common","isolated_Z"):
        if panel=="isolated_Z":
            old=old_query(w,task,domain)
            assert len(old)==2
            a,b=old[0]["start"],old[0]["stop"]
            x,start,_=scoring_input(w,task,"public")
            q,origin,axis=scoring_input(w,task,"F")
            assert axis==(a,b) and a-611>=origin
            assert array_hash(x[origin-start:origin-start+len(q)])==array_hash(q)
        else:
            old=[old_row(r,domain,task,panel) for r in archived if r["panel"]==panel]
            assert old
            a,b=old[0]["start"],old[0]["stop"]
            for r in old:
                if r["method"] in arms:
                    r["method"]+="_240"
            for r in old_ablations:
                if r["method"] in ABLATIONS:
                    old.append(old_row(dict(r,method=r["method"]+"_240"),domain,task,panel))
        assert all((r["start"],r["stop"])==(a,b) for r in old)
        axis=np.arange(a,b)
        label=y[axis]
        assert all(r["positives"]==label.sum() and r["points"]==len(axis) for r in old)
        results=old[:]
        for arm,(ix,s,digest) in bank.items():
            if panel=="isolated_Z" and arm not in ("native","history"):
                continue
            select=np.searchsorted(ix,axis)
            np.testing.assert_array_equal(ix[select],axis)
            key=(arm,a,b)
            if key not in cache:
                cache[key]=ranked(label,s[select],scorer)
            metrics,error=cache[key]
            results.append(dict(dataset=domain,task=task,panel=panel,method=arm+"_1920",seed=2025,
                 origin="new_forward" if panel!="isolated_Z" else "new_public_slice",
                 start=a,stop=b,points=len(axis),positives=int(label.sum()),
                 bank_sha256=digest,independent_AP_ROC_error=error,**metrics))
        complete.extend(results)
        diffs.extend(paired(results))
    print("EVALUATED",task,flush=True)
    return complete,diffs


def source_manifest(w,out,contract):
    fits,curves,checks,update_log=[],[],[],[]
    for fold,arms in ARMS.items():
        bind=contract["folds"][fold]
        for arm in arms:
            root=out/fold/"source"/arm
            receipt=read(root/"receipt.json")
            terminal_path=root/"terminal.pt"
            assert sha(terminal_path)==receipt["terminal_sha256"]
            assert receipt["steps"]==BUDGET and receipt["plan_sha256"]==bind["new_plan_sha256"]
            assert sha(root/"selected.pt")==receipt["sha256"]
            term=torch.load(terminal_path,map_location="cpu",weights_only=True)
            choice=torch.load(root/"selected.pt",map_location="cpu",weights_only=True)
            assert term["step"]==BUDGET and choice["step"]==receipt["selected_step"]
            assert set(int(x["step"].item()) for x in term["optimizer"]["state"].values())=={BUDGET}
            vals=read(root/"select.json")
            train=read(root/"curve.json")
            assert term["select"]==vals and term["curve"]==train and len(train)==BUDGET
            assert [r["step"] for r in vals]==list(range(0,BUDGET+1,40))
            assert min(vals,key=lambda r:(r["copy"],r["step"]))["step"]==choice["step"]
            prior,_=references(w,fold,arm)
            start=0
            if bind["resumed_all"]:
                cont=read(root/"continuation.json")
                assert cont["first_step"]==PREFIX and cont["optimizer_step_counts"]==[PREFIX]
                assert cont["parent_state_sha256"]==bind["checkpoints"][arm]["state_sha256"]
                assert vals[:7]==read(prior/"select.json") and train[:PREFIX]==read(prior/"curve.json")
                start=PREFIX
                checks.append(dict(fold=fold,arm=arm,**cont))
            assert receipt["extension_start_step"]==start
            fits.append(dict(fold=fold,path=str(root.relative_to(out)),added_updates=BUDGET-start,
                             selected_copy=min(v["copy"] for v in vals),
                             copy_240=vals[6]["copy"],terminal_copy=vals[-1]["copy"],**receipt))
            curves.extend(dict(fold=fold,arm=arm,selected=(r["step"]==choice["step"]),**r) for r in vals)
            update_log.extend(dict(fold=fold,arm=arm,executed_new=r["step"]>start,**r) for r in train)
    assert len(fits)==6
    save_rows(out/"training_manifest.csv",fits)
    save_rows(out/"source_select_curves.csv",curves)
    save_rows(out/"source_update_curves.csv",update_log)
    if checks:
        save_rows(out/"continuation_checks.csv",checks)
    return fits


def score_manifest(out,tasks):
    result=[]
    for folder in sorted((out/"scores/public").glob("*/*")):
        task,arm=folder.parts[-2:]
        assert task in tasks
        fold="tep_smd" if task in DUAL else "tep_hai"
        model=read(out/fold/"source"/arm/"receipt.json")["sha256"]
        for receipt in sorted(folder.glob("*.json")):
            r=read(receipt)
            path=receipt.with_suffix(".npz")
            assert sha(path)==r["score_sha256"] and r["checkpoint_sha256"]==model and not r["labels_read"]
            assert r["forwarded_points"]==r["points"] and r["reused_points"]==0
            with np.load(path) as z:
                idx=z["index"]
                footprint=array_hash(np.column_stack((z["history_start"],z["current_start"],idx+1)))
            result.append(dict(task=task,method=arm,fold=fold,path=str(path.relative_to(out)),
                               footprint_sha256=footprint,**r))
    assert {(r["task"],r["method"]) for r in result}=={(task,arm) for task in tasks
           for arm in ARMS["tep_smd" if task in DUAL else "tep_hai"]}
    save_rows(out/"score_manifest.csv",result)
    return result


def compare_probes(w,out):
    for domain in DUAL:
        original=csv_rows(w/PAPER/f"controlled_{domain}.csv")
        revised=csv_rows(out/f"controlled_{domain}.csv")
        keys=("domain","arm","block","lag","qualified","offset","bank_sha256")
        assert [tuple(r[k] for k in keys) for r in original]==[tuple(r[k] for k in keys) for r in revised]
    controls(out)
    rows=[dict(source_budget=budget,**r) for budget,root in ((PREFIX,w/PAPER),(BUDGET,out))
          for r in csv_rows(root/"controlled_summary.csv")]
    save_rows(out/"probe_comparison.csv",rows)


def evaluate(w,out,workers):
    started=time.monotonic()
    torch.set_num_threads(1)
    assert read(out/"queue_status.json")["complete"]
    contract=read(out/"budget_contract.json")
    public=w/PAPER/"public_entity.csv"
    ablations=w/PAPER/"structure_entity.csv"
    assert sha(public)==contract["prior_public_metrics_sha256"]
    assert sha(ablations)==contract["prior_structure_metrics_sha256"]
    ar=csv_rows(public)
    ab=csv_rows(ablations)
    tasks=list(DUAL)+list(read(w/SMD/"contract.json")["entities"])
    assert len(set(tasks))==30
    fits=source_manifest(w,out,contract)
    scores=score_manifest(out,tasks)
    args=[(w,out,d,[r for r in ar if r["task"]==d],[r for r in ab if r["task"]==d]) for d in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outputs=list(pool.map(evaluate_task,args))
    rows=[r for results,_ in outputs for r in results]
    comparisons=[r for _,pairs in outputs for r in pairs]
    absolute,diff=aggregate(rows,comparisons)
    for name,values in (("entity",rows),("entity_pairs",comparisons),("summary",absolute),
                        ("difference_summary",diff)):
        save_rows(out/f"{name}.csv",values)
    compare_probes(w,out)
    check=[r["independent_AP_ROC_error"] for r in rows if r["origin"]!="archived"]
    dump(out/"metric_review.json",dict(new_rows=len(check),old_rows=len(rows)-len(check),
          max_independent_AP_ROC_error=max(e for e in check if e is not None),
          VUS="unchanged LEFT implementation",scored_arms_are_source_selected_only=True,
          seconds=time.monotonic()-started))
    dump(out/"cost.json",dict(source_added_seconds=sum(r["seconds"] for r in fits),
         source_added_updates=sum(r["added_updates"] for r in fits),
         peak_train_bytes=max(r["peak_bytes"] for r in fits),
         scoring_seconds=sum(r["seconds"] for r in scores),scoring_points=sum(r["points"] for r in scores),
         peak_scoring_bytes=max(r["peak_bytes"] for r in scores),
         probes={d:read(out/f"controlled_{d}.json") for d in DUAL},
         queue_elapsed_seconds=(out/"queue_status.json").stat().st_mtime
                               -(out/"budget_contract.json").stat().st_mtime))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    evaluate(a.workspace,a.output,a.workers)
