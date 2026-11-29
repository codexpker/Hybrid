"""Rebuild fixed public and QUERY panels from full-precision banks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata

from .external_endpoint_metrics import new_bank
from .external_frozen_bank import DADA_SHA, RCD_PRIOR, OUT as EXTERNAL, cached_rcd
from .left_decoder_context_metrics import AUTHOR, MANIFEST
from .left_multisource import NATIVE
from .left_smd_reliability_eval import bank as smd_left_bank, ranked
from .native_v_conditioning import sha
from .timeradar_history_evaluation import bank, bounds
from .timeradar_history_experiment import ABLATIONS, FROZEN_HISTORY
from .timeradar_history_paper import DEV, F_ARMS, FROZEN, SMD, f_checkpoint, read, scoring_input
from .timeradar_history_smd import LABEL_MANIFEST, METRICS, OLD, array_hash, labels_for, verify_bank
from .trajectory_evaluation import labels, load_author_metric, save_rows
from .trajectory_experiment import ROLES, dump


DUAL = ("PSM", "SWAT")
ZERO = ("official", "native", "history")
LEFT = "LEFT"
RCD = "TimeRCD"
STAT = "Level deviation"
U_REFS = ("native_Z", "history_Z", "native_U", "joint_U", "frozen_U")
TIMING = {
    LEFT: "Offline W192; score available at window end",
    "DADA": "Offline W100; score available at window end",
    RCD: "Offline W5000; score available at actual window end",
    "CATCH": "Offline W192; score available at window end",
    "PCA": "Per timestamp",
    STAT: "Per timestamp",
}
PERMISSION = {
    "official": "Official pretrained TimeRadar, target normal scaler only",
    "native": "Official + normal continued project source training, target normal scaler only",
    "history": "Official + learned history on normal project source, target normal scaler only",
    LEFT: "Target-normal FIT and SELECT with full normal-prefix scaler",
    "DADA": "Official checkpoint, target full normal training scaler only",
    RCD: "Official checkpoint, target FIT-only scaler",
    "CATCH": "Target normal FIT and SELECT; FIT-only scaler",
    "PCA": "Target normal FIT-only scaler and PCA",
    STAT: "No learned parameters; uses TimeRadar's target-normal scaler",
}
PAIRS = {
    "F": (("history_F", "native_F"), ("history_F", "no_project_source_F"),
          ("history_F", "history_Z"), ("history_F", "frozen_U"),
          ("history_F", "normal_only_F"), ("native_F", "native_Z")),
    "structure": (("history", "self_history"), ("history", "fine_history"),
                  ("history", "native"), ("self_history", "native"), ("fine_history", "native")),
    "public_endpoint": (("history", "native"), ("history", "official")),
    "public_common": (("history", "native"), ("history", "official"), ("history", LEFT),
                      ("history", "DADA"), ("history", RCD), ("history", STAT)),
}


def group_hash(digests):
    return hashlib.sha256("\n".join(digests).encode("utf-8")).hexdigest()


def shard_bank(out, task, method, panel):
    root = out / "scores" / panel / task / method
    parts = sorted((read(p) for p in root.glob("*.json")), key=lambda r:r["part"])
    assert parts and [r["part"] for r in parts] == list(range(parts[0]["parts"]))
    arrays = []
    for receipt in parts:
        path = root / f'{receipt["part"]}.npz'
        assert sha(path) == receipt["score_sha256"] and not receipt["labels_read"]
        with np.load(path, allow_pickle=False) as data:
            idx = data["index"]
            np.testing.assert_array_equal(idx, np.arange(receipt["start"], receipt["stop"]))
            np.testing.assert_array_equal(data["available"], idx)
            np.testing.assert_array_equal(data["current_start"], idx - 99)
            np.testing.assert_array_equal(data["history_start"], idx - 611)
            assert len(idx) == receipt["points"]
            arrays.append((idx, data["score"]))
    assert len({r["numeric_input_sha256"] for r in parts}) == 1
    assert len({r["checkpoint_sha256"] for r in parts}) == 1
    idx, score = (np.concatenate(columns) for columns in zip(*arrays))
    np.testing.assert_array_equal(idx, np.arange(idx[0], idx[-1]+1))
    return idx, score, group_hash([r["score_sha256"] for r in parts])


def past_bank(root, task, arm, stage, key="score"):
    values = bank(root, task, arm, stage)
    idx = values["index"]
    np.testing.assert_array_equal(values["available"], idx)
    np.testing.assert_array_equal(values["history_start"], idx-611)
    np.testing.assert_array_equal(values["current_start"], idx-99)
    from .timeradar_history_evaluation import score_name
    folder = root / task / "scores" / score_name(stage, arm)
    digest = group_hash([read(p.with_suffix(".json"))["sha256"] for p in sorted(folder.glob("*.npz"))])
    return idx, values[key], digest


def truth(w, task):
    if task in DUAL:
        return labels(w, task)
    file = w / OLD / "evaluation_manifest_full28.json"
    assert sha(file) == LABEL_MANIFEST
    return labels_for(w, task, read(file))


def public_refs(w, out, task, y, core):
    domain = task if task in DUAL else "SMD"
    refs, missing = {}, []
    if task in DUAL:
        root = w / NATIVE / task / "native"
        path = root / "raw_scores.npz"
        digest = read(root / "SCORE_RECEIPT.json")["bank_sha256"]
        assert sha(path) == digest
        with np.load(path, allow_pickle=False) as z:
            refs[LEFT,2025] = (z["absolute_time_index"] - (132481 if task=="PSM" else 0),
                               z["canonical_score"], digest)
        manifest = next(p for p in read(w/MANIFEST)["panels"]
                        if p["dataset"] == task and p["track"] == "offline-readout")
        for row in manifest["rows"]:
            if row["method"] not in ("CATCH W192", "PCA residual"):
                continue
            name = "CATCH" if row["method"] == "CATCH W192" else "PCA"
            path = w / row["path"]
            assert sha(path) == row["sha256"]
            with np.load(path, allow_pickle=False) as z:
                idx = (z[row["index_key"]].reshape(-1)-row["index_offset"]
                       if row["index_key"] else np.arange(*row["input_scored_axis"]))
                score = z[row["score_key"]].reshape(-1)
            assert len(score) == len(idx) == row["stored_scored_count"]
            refs[name,row.get("archived_seed") or 0] = (idx, score, row["sha256"])
    else:
        i,s,_,digest = smd_left_bank(w,task,"scratch_N","TEST")
        refs[LEFT,2025] = (i,s,digest)
    if task == "SWAT":
        for method in ("DADA", RCD):
            path = out / "external" / task / f"{method}.npz"
            if not path.with_suffix(".json").is_file():
                missing.append((method, "No sealed full-TEST score from the pinned frozen checkpoint"))
                continue
            receipt = read(path.with_suffix(".json"))
            assert sha(path)==receipt["bank_sha256"] and not receipt["labels_read"]
            with np.load(path, allow_pickle=False) as z:
                index, score = z["index"], z["score"]
                if method == RCD:
                    np.testing.assert_array_equal(score, z["head_logits"][:,1]-z["head_logits"][:,0])
                    np.testing.assert_array_equal(z["available_index"], z["window_end_index"])
                else:
                    np.testing.assert_array_equal(z["available_index"],
                                                  495000 +(index-495000)//100*100+99)
            refs[method,0] = (index, score, receipt["bank_sha256"])
    else:
        path = w / EXTERNAL / "AXES_AND_INPUTS.json"
        spec = next(row for row in read(path)["records"]
                    if row["domain"]==domain and row["entity"]==task)
        result,_ = new_bank(w,spec,"DADA",DADA_SHA["pytorch_model.bin"],sha(path))
        refs["DADA",0] = result
        results = cached_rcd(w,task,len(y))
        data,digest = results["B_fit_only"]
        refs[RCD,0] = (data["index"],data["score"],digest)
    for name in ("CATCH", "PCA"):
        if all(k[0]!=name for k in refs):
            missing.append((name,"No compatible complete-test checkpoint or score bank in the admitted assets"))
    std, origin, spans = scoring_input(w,task,"public")
    np.testing.assert_array_equal(core, np.arange(*spans))
    level = np.where(abs(std)<1, 0.5*std**2, abs(std)-0.5).mean(-1)
    refs[STAT,0] = (np.arange(origin,origin+len(std)),level,array_hash(level))
    return refs,missing


def queries(w, out, task, spec):
    y = truth(w, task)
    lo,hi = bounds(task,"U") if task in DUAL else spec["query_scored"]
    axis = np.arange(lo,hi)
    outputs = {}
    for stage,arm,key in (("Z","native","native_Z"),("Z","history","history_Z"),
                          ("U","native","native_U"),("U","history","joint_U"),
                          ("U",FROZEN_HISTORY,"frozen_U")):
        if task in DUAL:
            vals = past_bank(w/(FROZEN if arm==FROZEN_HISTORY else DEV),task,arm,stage)
        else:
            scores,receipt = verify_bank(w/SMD,spec,task,arm,stage)
            vals = axis,scores,receipt["bank_sha256"]
        outputs[key,2025] = vals
    f_list = [method for method in F_ARMS if method!="normal_only_F" or task in DUAL]
    receipts = [read(f_checkpoint(out, task, method).with_name("receipt.json")) for method in f_list]
    assert len({r["support_plan"] for r in receipts}) == len({r["support_values"] for r in receipts}) == 1
    assert len({r["scale"] for r in receipts})==1
    assert all(r["steps"]==240 and r["copy_windows"]==7680 for r in receipts)
    for method in f_list:
        values = shard_bank(out, task, method, "F")
        np.testing.assert_array_equal(values[0],axis)
        outputs[method,2025] = values
    return [("F",axis,outputs)],y,[]


def public(w, out, task, panel):
    y = truth(w,task)
    if task in DUAL:
        native = past_bank(w/DEV,task,"native","Z")
        zero = {(k,0 if k=="official" else 2025):
                   (past_bank(w/DEV,task,k,"Z") if k!="official"
                    else past_bank(w/DEV,task,"native","Z","official")) for k in ZERO}
        axis = native[0]
    else:
        zero = {(k,0 if k=="official" else 2025):shard_bank(out,task,k,"public") for k in ZERO}
        axis = zero["native",2025][0]
    assert all(np.array_equal(r[0],axis) for r in zero.values())
    if panel=="structure":
        for method in ABLATIONS:
            values = shard_bank(out,task,method,"structure")
            np.testing.assert_array_equal(values[0],axis)
            zero[method,2025] = values
        return [("structure",axis,zero)],y,[]
    refs,missing = public_refs(w,out,task,y,axis)
    for idx,score,_ in refs.values():
        assert np.isfinite(score).all() and idx.shape==score.shape
        np.testing.assert_array_equal(idx, np.arange(idx[0],idx[-1]+1))
    a = max([int(axis[0])]+[int(r[0][0]) for r in refs.values()])
    b = min([int(axis[-1])+1]+[int(r[0][-1])+1 for r in refs.values()])
    assert a==axis[0] and b>=axis[-1]-191
    common = np.arange(a,b)
    return [("public_endpoint",axis,zero),("public_common",common,{**zero,**refs})],y,missing


def measure(arguments):
    w,out,panel,task,spec = arguments
    domain = task if task in DUAL else "SMD"
    panels,y,missing = (queries(w,out,task,spec) if panel=="F" else public(w,out,task,panel))
    scorer = load_author_metric(w/AUTHOR)
    results,paired = [],[]
    seen = {}
    for name,axis,outputs in panels:
        metrics = {}
        for (m,seed),(i,s,digest) in outputs.items():
            at = np.searchsorted(i,axis)
            np.testing.assert_array_equal(i[at],axis)
            current = np.asarray(s[at],dtype=np.float64)
            key = (m,seed,int(axis[0]),int(axis[-1]))
            if key not in seen:
                seen[key] = ranked(y[axis],current,scorer)
            measures,error=seen[key]
            metrics[m,seed] = measures
            results.append(dict(panel=name,dataset=domain,task=task,method=m,seed=seed,
                start=int(axis[0]),stop=int(axis[-1])+1,points=len(axis),positives=int(y[axis].sum()),
                timing=TIMING.get(m, "Causal at TimeRadar W100 endpoint"),
                permission=PERMISSION.get(m,"Fixed matched training or QUERY protocol"),
                bank_sha256=digest,independent_AP_ROC_error=error,**measures))
        for first,second in PAIRS[name]:
            a = next((r for (m,_),r in metrics.items() if m==first),None)
            b = next((r for (m,_),r in metrics.items() if m==second),None)
            if a is not None and b is not None:
                paired.append(dict(panel=name,dataset=domain,task=task,method=first,reference=second,
                    **{k:a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in METRICS}))
    print("EVALUATED",panel,task,flush=True)
    return results,paired,[dict(dataset=domain,task=task,method=m,reason=r) for m,r in missing]


def aggregate(rows, pairs):
    absolute, differences = [], []
    keys = ("panel","dataset","method","seed")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    for key,group in groups.items():
        absolute.append(dict(zip(keys,key),tasks=len(group),points=sum(r["points"] for r in group),
           **{k+"_n":sum(r[k] is not None for r in group) for k in METRICS},
           **{k:np.mean([r[k] for r in group if r[k] is not None]) if any(r[k] is not None for r in group)
              else None for k in METRICS}))
    keys = ("panel","dataset","method","reference")
    groups = {}
    for row in pairs:
        groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    for key,group in groups.items():
        for k in METRICS:
            x = np.asarray([r[k] for r in group if r[k] is not None])
            if x.size:
                differences.append(dict(zip(keys,key),metric=k,n=len(x),mean=np.mean(x),
                   median=np.median(x),sample_sd=np.std(x,ddof=1) if len(x)>1 else None,
                   wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum())))
    return absolute,differences


def report(w,out,panel,workers,task_group):
    args = []
    contract = read(w/SMD/"contract.json")
    if panel=="F":
        tasks = read(out/"paper_contract.json")["tasks"]
    elif panel=="structure":
        tasks = DUAL
    else:
        tasks = [*DUAL,*contract["entities"]]
        if task_group=="dual":
            tasks = DUAL
        elif task_group=="smd":
            tasks = list(contract["entities"])
    for task in tasks:
        args.append((w,out,panel,task,contract["entities"].get(task)))
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outputs=list(pool.map(measure,args))
    rows,pairs,missing = ([item for batch in outputs for item in batch[i]] for i in range(3))
    absolute,differences=aggregate(rows,pairs)
    prefix=panel if task_group=="all" else f"{panel}_{task_group}"
    for name,data in (("entity",rows),("entity_pairs",pairs),("summary",absolute),
                      ("difference_summary",differences),("missing",missing)):
        if data:
            save_rows(out/f"{prefix}_{name}.csv",data)
    dump(out/f"{prefix}_metric_review.json",dict(metric_rows=len(rows), tasks=len(tasks),
        VUS="pinned LEFT evaluator; no independent VUS implementation",
        AP_ROC_independent_error_max=max(r["independent_AP_ROC_error"] or 0 for r in rows),
        undefined_rows=sum(r["independent_AP_ROC_error"] is None for r in rows),
        seconds=time.monotonic()-started))


def controls(out):
    def auc(negative,positive):
        return (rankdata(np.r_[negative,positive])[len(negative):].sum()
                -len(positive)*(len(positive)+1)/2)/(len(positive)*len(negative))

    result=[]
    for domain in DUAL:
        with (out/f"controlled_{domain}.csv").open() as f:
            rows=list(csv.DictReader(f))
        for arm in ("native","history"):
            selected=[r for r in rows if r["arm"]==arm and r["qualified"]=="True"]
            if not selected:
                result.append(dict(dataset=domain,arm=arm,panel="qualified",points=0))
                continue
            clean,lag,amp=(np.array([float(r[k]) for r in selected])
                           for k in ("clean","shift","amplitude_control"))
            result.append(dict(dataset=domain,arm=arm,panel="qualified",points=len(clean),
                matched_edit_blocks=len({(r["block"],r["lag"]) for r in selected}),
                lag_vs_clean_AUC=auc(clean,lag),amplitude_vs_clean_AUC=auc(clean,amp),
                lag_vs_amplitude_AUC=auc(amp,lag),median_lag_minus_clean=np.median(lag-clean),
                median_amp_minus_clean=np.median(amp-clean),median_lag_minus_amp=np.median(lag-amp)))
    save_rows(out/"controlled_summary.csv",result)


def delivery(w, out):
    contract = read(out/"paper_contract.json")
    assert read(out/"queue_status.json")["complete"]
    assert read(out/"F_metric_review.json")["metric_rows"]==98
    assert read(out/"structure_metric_review.json")["metric_rows"]==10
    assert read(out/"public_dual_metric_review.json")["tasks"]==2
    assert read(out/"public_smd_metric_review.json")["tasks"]==28
    folds = read(w/SMD/"contract.json")["entities"]
    eligibility = read(w/SMD/"F_support_eligibility.json")["domains"]
    train, scores, supports = [], [], []
    for domain in contract["tasks"]:
        if domain not in DUAL:
            assert domain in folds
        for arm,(backbone,initial,ranking) in F_ARMS.items():
            if not ranking and domain not in DUAL:
                continue
            path = f_checkpoint(out,domain,arm)
            info = read(path.with_name("receipt.json"))
            assert sha(path)==info["sha256"] and info["active_history"]==(backbone=="history")
            assert info["ranking"]==ranking and info["initial"]==initial
            if initial=="source":
                parent = w/(DEV if domain in DUAL else SMD)/"source"/backbone/"receipt.json"
                assert info["source"]==read(parent)["sha256"]
            else:
                assert info["source"] is None and info["full_official_and_initial_history_state"]
            train.append(dict(dataset=domain if domain in DUAL else "SMD",task=domain,
                method=arm,path=str(path.relative_to(out)),stage="F",**info))
    assert len(train)==38
    for method in ABLATIONS:
        path=out/"source"/method/"selected.pt"
        receipt=read(path.with_name("receipt.json"))
        matched=read(w/DEV/"source/history/receipt.json")
        assert sha(path)==receipt["sha256"] and receipt["plan_sha256"]==matched["plan_sha256"]
        assert receipt["steps"]==240 and receipt["parent"]==matched["parent"]
        train.append(dict(dataset="PSM/SWAT",task="shared source",method=method,
                          path=str(path.relative_to(out)),stage="source",**receipt))
    for task in [*DUAL,*folds]:
        info = contract["support"].get(task)
        supports.append(dict(task=task,dataset=task if task in DUAL else "SMD",eligible=info is not None,
            reason="" if info else "Incomplete legal event, 512-point normal block or both",
            anomaly_events=1 if info else None,
            anomaly_label_points=info["anomaly_label_points"] if info else None,
            normal_label_points=info["normal_label_points"] if info else None,
            positive_endpoints=info["positive_endpoints"] if info else None,
            normal_endpoints=info["normal_endpoints"] if info else None,
            extra_unlabeled_numeric_points=(info.get("additional_unlabeled_history_points",
                info.get("extra_unlabeled_numeric_points")) if info else None),
            support_plan_sha256=info["plan_sha256"] if info else None,
            support_input_sha256=info["inputs_sha256"] if info else None))
    assert {s["task"] for s in supports if s["eligible"]}==set(contract["tasks"])
    assert {s["entity"] for s in eligibility if s["eligible"]}==set(contract["tasks"])-set(DUAL)
    for path in sorted((out/"scores").glob("*/*/*/*.json")):
        panel,task,method,file=path.relative_to(out/"scores").parts
        r=read(path)
        assert sha(path.with_suffix(".npz"))==r["score_sha256"] and not r["labels_read"]
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as bank:
            idx = bank["index"]
            np.testing.assert_array_equal(bank["history_start"],idx-611)
            np.testing.assert_array_equal(bank["current_start"],idx-99)
            np.testing.assert_array_equal(bank["available"],idx)
            footprint = array_hash(np.column_stack((idx-611,idx-99,idx+1)))
        scores.append(dict(panel=panel,task=task,method=method,path=str(path.with_suffix(".npz").relative_to(out)),
            footprint_sha256=footprint,
            **{"forwarded_points":r.get("forwarded_points",r["points"]),
               "reused_points":r.get("reused_points",0),**r}))
    assert {(r["task"],r["method"]) for r in scores if r["panel"]=="F"}=={
        (r["task"],r["method"]) for r in train if r["stage"]=="F"}
    save_rows(out/"training_manifest.csv",train)
    save_rows(out/"score_shard_manifest.csv",scores)
    save_rows(out/"F_support_budget.csv",supports)
    compute = {}
    for stage,rows in [("F_training",[r for r in train if r["stage"]=="F"]),
                       ("structure_training",[r for r in train if r["stage"]=="source"])] + [
                           (p+"_scoring",[r for r in scores if r["panel"]==p])
                           for p in ("F","public","structure")]:
        compute[stage]=dict(records=len(rows),process_seconds=sum(r["seconds"] for r in rows),
                            peak_bytes=max(r["peak_bytes"] for r in rows))
        if stage.endswith("_scoring"):
            compute[stage].update(scored_points=sum(r["points"] for r in rows),
                                  forwarded_points=sum(r["forwarded_points"] for r in rows),
                                  reused_points=sum(r["reused_points"] for r in rows))
    compute["external_scoring"]={p.stem:read(p) for p in (out/"external"/"SWAT").glob("*.json")}
    compute["controlled_scoring"]={d:read(out/f"controlled_{d}.json") for d in DUAL}
    compute["queue_elapsed_seconds"]=(out/"queue_status.json").stat().st_mtime-(out/"paper_contract.json").stat().st_mtime
    compute["convention"]="summed elapsed GPU process time, not exclusive allocation"
    dump(out/"cost.json",compute)


def merge_public(out):
    for part in ("entity","entity_pairs","summary","difference_summary","missing"):
        rows=[]
        for run in ("dual","smd"):
            path=out/f"public_{run}_{part}.csv"
            if path.is_file():
                with path.open() as stream:
                    rows.extend(csv.DictReader(stream))
        assert rows
        save_rows(out/f"public_{part}.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",choices=("F","structure","public","controlled","delivery","merge-public"))
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--task-group",choices=("all","dual","smd"),default="all")
    a=p.parse_args()
    if a.panel=="controlled":
        controls(a.output)
    elif a.panel=="delivery":
        delivery(a.workspace,a.output)
    elif a.panel=="merge-public":
        merge_public(a.output)
    else:
        report(a.workspace,a.output,a.panel,a.workers,a.task_group)
