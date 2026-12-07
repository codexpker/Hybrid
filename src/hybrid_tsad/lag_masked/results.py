"""Read only sealed score banks. No labels are available to the training package."""
import json,time
from collections import defaultdict,Counter
from statistics import median
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .data import ROOT,Target,tasks,write,digest

M=["AP","ROC_AUC","VUS_PR","VUS_ROC"]

def read_csv(path):
    # Hashes are opaque identities, even if their prefix looks like scientific notation.
    # Explicit types also preserve leading zeros and bypass unsafe numeric inference.
    ids=("bank","parent","plan","input","checkpoint","code","numeric",
         "bank_sha256","parent_sha256","selected_sha","selected_sha256","checkpoint_sha256")
    return pd.read_csv(path,dtype={key:str for key in ids})


def collect():
    # Serialize label-side CPU collection; no model or score bank is modified.
    from filelock import FileLock,Timeout
    ROOT.mkdir(parents=True,exist_ok=True)
    try:
        with FileLock(str(ROOT/"collect.lock"),timeout=0):
            _collect()
        return True
    except Timeout:
        print(json.dumps(dict(collect_busy=True)),flush=True)
        return False

def remaining_projection(manifest,completed):
    """Read-only scheduling estimate; never consult labels, metrics or losses."""
    lookup={j["id"]:j for j in manifest}
    timings=defaultdict(list)
    for record in completed:
        j=lookup.get(record["job"])
        if j is None:continue  # Superseded implementation repairs are costs, not timing matches.
        kind=j["kind"];mode=j.get("mode",j.get("stage"));arm=j["arm"];task=j.get("task")
        # A source job's task=None key occurs twice; count each duration once.
        for key in set(((kind,mode,arm,task),(kind,mode,arm,None),(kind,None,arm,None),(kind,None,None,None))):
            timings[key].append(record["seconds"])
    remaining=[j for j in manifest if not Path(j["output"]).exists()]
    totals=defaultdict(float);unmeasured=[]
    for j in remaining:
        kind=j["kind"];mode=j.get("mode",j.get("stage"));arm=j["arm"];task=j.get("task")
        modes=[mode]
        if kind=="adapt" and mode in ("N","scratch_N"):modes += ["N","U"]
        if kind=="score" and mode in ("N","scratch_N"):modes += ["Z"]
        keys=[(kind,m,arm,task) for m in dict.fromkeys(modes)]
        keys += [(kind,m,arm,None) for m in dict.fromkeys(modes)]
        keys += [(kind,None,arm,None),(kind,None,None,None)]
        samples=next((timings[k] for k in keys if timings[k]),None)
        if samples:totals[kind]+=median(samples)/3600
        else:unmeasured.append(j["id"])
    hours=sum(totals.values())
    return dict(epoch=time.time(),planned_jobs=len(manifest),completed_jobs=len(manifest)-len(remaining),
        remaining_jobs=len(remaining),remaining_adaptation_endpoints=dict(Counter(j["mode"] for j in remaining if j["kind"]=="adapt")),
        projected_remaining_process_hours=hours,four_card_ideal_hours=hours/4,
        remaining_process_hours_by_kind=dict(totals),unmeasured_jobs=unmeasured,
        low_high_throughput_scenarios=[hours*.8,hours*1.35],scenarios_not_statistical_confidence_intervals=True,
        assumptions="Matched job kind/mode/arm/task medians where observed, then pooled medians. N/scratch_N fall back to N or U training; their public scoring falls back to Z. Full durations include in-flight jobs. CPU publishing, channel/domain variation and final tail idle are not modeled.")

def _collect():
    collect_start=time.perf_counter();collect_cpu=time.process_time()
    from ..native_fraction.revision_metrics import measure
    paths=sorted(ROOT.glob("banks/*/*/*/*/receipt.json"))
    correcting_rank_panel=(ROOT/"rank_panel_repair_pending.json").exists()
    if correcting_rank_panel:paths=[p for p in paths if p.parent.name!="scratch_F"]
    pending=[p for p in paths if not (p.parent/"metrics.csv").exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=8) as pool:
            list(pool.map(measure,pending))
    tables=[];ids=[]
    qualification=[]
    for task in tasks():
        t=Target(task)
        qualification.append(dict(task=task,eligible=t.identity["eligible"],
                                  support=json.dumps(t.f_qualification)))
    (ROOT/"published").mkdir(parents=True,exist_ok=True)
    pd.DataFrame(qualification).to_csv(ROOT/"published"/"qualification.csv",index=False)
    for p in paths:
        write(ROOT/"collect_read_cursor.json",dict(path=str(p.parent/"metrics.csv")))
        cfg=json.loads(p.read_text());t=read_csv(p.parent/"metrics.csv")
        t["arm"]=p.parents[2].name;t["stage"]=p.parent.name
        tables.append(t)
        ids.append(dict(seed=cfg["seed"],arm=t["arm"].iloc[0],task=cfg["task"],
             stage=p.parent.name,bank=cfg["bank"],checkpoint=cfg["parent"],
             input=cfg["input"]["numeric"],plan=cfg["input"]["plan"],seconds=cfg["seconds"]))
    pub=ROOT/"published";pub.mkdir(parents=True,exist_ok=True)
    if tables:
        pd.concat(tables,ignore_index=True).to_csv(pub/"entity.csv",index=False)
        pd.DataFrame(ids).to_csv(pub/"identities.csv",index=False)
    curves=[];source=[];adapt=[]
    for p in ROOT.glob("models/*/*/*/curve.json"):
        for row in json.loads(p.read_text()):
            curves.append(dict(seed=int(p.parents[2].name),arm=p.parents[1].name,stage=p.parent.name,**row))
    for p in ROOT.glob("models/*/*/*/done.json"):
        v=json.loads(p.read_text());v["path"]=str(p)
        if "target_labels_read" in v:
            # Historical key meant QUERY, but F/N intentionally use their declared labels.
            # Preserve that receipt field verbatim under an explicit legacy name.
            v["legacy_target_labels_read_field"]=v.pop("target_labels_read")
            v["query_labels_used_for_training"]=False
            v["normal_target_training_labels_used"]=v.get("mode") in ("N","scratch_N","F","normal_support","scratch_F")
            v["event_support_labels_used"]=v.get("mode") in ("F","scratch_F")
        if correcting_rank_panel and v.get("mode")=="scratch_F":continue
        (source if "selected" in v else adapt).append(v)
    for name,rows in (("source_curves",curves),("source_models",source),("adapted_models",adapt)):
        if rows:pd.DataFrame(rows).to_csv(pub/(name+".csv"),index=False)
    normal=[]
    for v in adapt:
        if v["mode"] not in ("N","scratch_N"):continue
        path=Path(v["path"]).with_name("normal_diagnostic.json")
        if not path.exists():continue  # A running N writes its fixed diagnostic after its checkpoint.
        raw=pd.DataFrame(json.loads(path.read_text()))
        for role,g in raw.groupby("role"):
            count=int(g["count"].sum());assert count>0
            normal.append(dict(seed=v["seed"],arm=v["arm"],mode=v["mode"],task=v["task"],
                role=role,windows=count,mse=float(np.average(g.mse,weights=g["count"])),
                loss=float(np.average(g.loss,weights=g["count"])),checkpoint=v["checkpoint"],
                permission="known-normal target FIT; SELECT diagnostic only, not selection"))
    if normal:pd.DataFrame(normal).to_csv(pub/"normal_diagnostic_entity.csv",index=False)
    mechanisms=[]
    for p in ROOT.glob("mechanisms/*/*/*/metrics.csv"):
        if correcting_rank_panel and p.parent.name.startswith("scratch_F"):continue
        t=read_csv(p);t["seed"]=int(p.parents[2].name);t["arm"]=p.parents[1].name;t["stage"]=p.parent.name
        receipt=json.loads((p.parent/"receipt.json").read_text())
        t["adaptation_task"]=receipt.get("task") or "shared"
        t["mode"]=receipt["stage"]
        # These are the two fixed generator families, not label-selected subgroups.
        t["family"]=np.where(t.noise.eq(.1),"platform","response")
        mechanisms.append(t)
    if mechanisms:pd.concat(mechanisms,ignore_index=True).to_csv(pub/"mechanism.csv",index=False)
    # Parent source banks and external rows are reused only after exact axis & truth-denominator checks.
    references=[];external_path=Path("results/local_evidence_v1/published/entity.csv")
    if external_path.exists():
        ext=read_csv(external_path)
        selected=ext[(ext.panel=="public") & ext.method.isin(
          ["official","LEFT","DADA","TimeRCD","CATCH_0","CATCH_1","CATCH_2","PCA","Level deviation"])]
        from ..native_fraction.measure import labels
        from ..timeradar_history_paper import PAPER
        meta=read_csv(Path(PAPER)/"public_entity.csv")
        for row in selected.to_dict("records"):
            a,b=Target(row["task"]).panels["public"]
            assert (int(row["start"]),int(row["stop"]))==(a,b)
            assert int(row["positives"])==int(labels(row["task"])[a:b].sum())
            matches=meta[(meta.task==row["task"]) & meta.bank_sha256.eq(row["bank"])]
            permissions="archived permission; see source row"
            timing="archived method-specific availability"
            if len(matches):
                permissions=str(matches.iloc[0]["permission"]);timing=str(matches.iloc[0]["timing"])
            row.update(arm=row.pop("method"),stage="Z",seed=None,training=permissions,
                       availability=timing,reuse="verified exact W192-common endpoints and positives; archived metric")
            references.append(row)
    for seed in (2025,2026,2027):
        for task in tasks():
            p=Path("results/protected_peer_state/banks")/task/f"peer_{seed}_source"
            if not (p/"receipt.json").exists():continue
            receipt=json.loads((p/"receipt.json").read_text())
            assert digest(p/"scores.npz")==receipt["bank"]
            assert receipt["input"]["numeric"]==Target(task).identity["numeric"]
            for row in read_csv(p/"metrics.csv").query("name=='Z'").to_dict("records"):
                a,b=Target(task).panels[row["panel"]]
                assert (row["start"],row["stop"])==(a,b)
                row.update(arm="4c working reference",stage="Z",seed=seed,
                           training="TEP+HAI normal source; inherited target scaler",
                           availability="original 72-point model endpoint",
                           reuse="same input SHA, exact common endpoints, sealed bank SHA")
                references.append(row)
    if references:pd.DataFrame(references).to_csv(pub/"references.csv",index=False)
    from .queue import jobs
    manifest=jobs()
    counts={};progress=[]
    for j in manifest:
        lock=ROOT/"queue"/(j["id"]+".lock")
        if correcting_rank_panel and j.get("mode",j.get("stage"))=="scratch_F":state="correction_pending"
        elif Path(j["output"]).exists():state="completed"
        elif (ROOT/"queue"/(j["id"]+".failed.json")).exists():state="failed"
        elif lock.exists():
            try:
                claim=json.loads(lock.read_text())
                state="phase_wait" if any(k=="guard_for" or k.startswith("guard_for_") for k in claim) else "running"
            except (FileNotFoundError,json.JSONDecodeError):
                state="claim_transition"
        else:state="pending"
        key=(j["kind"],j.get("mode",j.get("stage")),state)
        counts[key]=counts.get(key,0)+1
        progress.append(dict(seed=j["seed"],arm=j["arm"],kind=key[0],mode=key[1],status=state))
    scope=[dict(kind=k[0],mode=k[1],status=k[2],count=v) for k,v in counts.items()]
    auxiliary_mechanisms=sum(bool(json.loads(p.read_text()).get("intervention"))
                             for p in ROOT.glob("mechanisms/*/*/*/receipt.json"))
    if auxiliary_mechanisms:
        scope.append(dict(kind="mechanism_readout_control",mode="Z",status="completed",count=auxiliary_mechanisms))
    pd.DataFrame(scope).to_csv(pub/"scope.csv",index=False)
    endpoint=pd.DataFrame(progress).groupby(["seed","arm","kind","mode"],dropna=False).status.value_counts().unstack(fill_value=0)
    endpoint["planned"]=endpoint.sum(axis=1)
    endpoint.reset_index().to_csv(pub/"endpoint_progress.csv",index=False)
    completed=[]
    completion_paths=list((ROOT/"queue").glob("*.completed.json"))+list((ROOT/"archives").glob("*/queue/*.completed.json"))
    for p in completion_paths:
        record=json.loads(p.read_text())
        archived=p.parent!=ROOT/"queue"
        record["job"]=("archived_calibration/" if archived else "")+p.name.removesuffix(".completed.json")
        record["archived_implementation_correction"]=archived
        record["finished_epoch"]=p.stat().st_mtime
        record["started_epoch"]=record["finished_epoch"]-record["seconds"]
        completed.append(record)
    if completed:
        timing=pd.DataFrame(completed)
        timing.to_csv(pub/"compute.csv",index=False)
        now=time.time();cost=[]
        for worker,g in timing.groupby("worker"):
            end_file=ROOT/"queue"/f"worker{int(worker)}_done.json"
            end=json.loads(end_file.read_text())["time"] if end_file.exists() else now
            cost.append(dict(worker=int(worker),completed_jobs=len(g),
                             completed_job_hours=g.seconds.sum()/3600,
                             reserved_slot_envelope_hours=(end-g.started_epoch.min())/3600,
                             envelope_definition="first job start to observation/completion; includes idle/reload gaps, not exact billed process time"))
        pd.DataFrame(cost).to_csv(pub/"cost_summary.csv",index=False)
    write(pub/"remaining_projection.json",remaining_projection(manifest,completed))
    aux=[]
    for p in ROOT.glob("*_cost.json"):
        v=json.loads(p.read_text())
        if "seconds" in v:aux.append(dict(operation=p.stem,seconds=v["seconds"],process_hours=v["seconds"]/3600))
    if aux:pd.DataFrame(aux).to_csv(pub/"auxiliary_compute.csv",index=False)
    timed={v["job"] for v in completed}
    untimed=[dict(id=j["id"],kind=j["kind"]) for j in manifest
             if Path(j["output"]).exists() and j["id"] not in timed]
    write(pub/"cost_coverage.json",dict(planned_jobs=len(manifest),
        completed_outputs=sum(Path(j["output"]).exists() for j in manifest),
        timed_main_jobs=sum(j["id"] in timed for j in manifest),untimed_completed_jobs=untimed,
        archived_repair_timing_records=sum(v["archived_implementation_correction"] for v in completed),
        known_auxiliary_seconds=sum(v["seconds"] for v in aux),
        limitation="No duration is invented for unmetered early checks/launches. Worker-slot envelopes include idle/reload time and are not exact GPU billing."))
    write(pub/"status.json",dict(as_of_epoch=time.time(),source_phases_done=len(source),adaptations_done=len(adapt),
          sealed_banks=len(paths),measured_banks=len(paths),mechanisms=len(mechanisms),
          scientific_effect="not inferred from completeness",development_exposure=True))
    with (ROOT/"collect_runtime.jsonl").open("a") as f:
        f.write(json.dumps(dict(epoch=time.time(),wall_seconds=time.perf_counter()-collect_start,
                                main_cpu_seconds=time.process_time()-collect_cpu,
                                note="CPU metric children and pre-instrumentation calls are not included in main CPU time"))+"\n")
    print(json.dumps(dict(sealed_banks=len(paths),new_metrics=len(pending),source_phases=len(source))),flush=True)
