"""Read only sealed score banks. No labels are available to the training package."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .data import ROOT,Target,tasks,write,digest

M=["AP","ROC_AUC","VUS_PR","VUS_ROC"]

def collect():
    from ..native_fraction.revision_metrics import measure
    paths=sorted(ROOT.glob("banks/*/*/*/*/receipt.json"))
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
        cfg=json.loads(p.read_text());t=pd.read_csv(p.parent/"metrics.csv")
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
        (source if "selected" in v else adapt).append(v)
    for name,rows in (("source_curves",curves),("source_models",source),("adapted_models",adapt)):
        if rows:pd.DataFrame(rows).to_csv(pub/(name+".csv"),index=False)
    mechanisms=[]
    for p in ROOT.glob("mechanisms/*/*/*/metrics.csv"):
        t=pd.read_csv(p);t["seed"]=int(p.parents[2].name);t["arm"]=p.parents[1].name;t["stage"]=p.parent.name
        mechanisms.append(t)
    if mechanisms:pd.concat(mechanisms,ignore_index=True).to_csv(pub/"mechanism.csv",index=False)
    # Parent source banks and external rows are reused only after exact axis & truth-denominator checks.
    references=[];external_path=Path("results/local_evidence_v1/published/entity.csv")
    if external_path.exists():
        ext=pd.read_csv(external_path)
        selected=ext[(ext.panel=="public") & ext.method.isin(
          ["official","LEFT","DADA","TimeRCD","CATCH_0","CATCH_1","CATCH_2","PCA","Level deviation"])]
        from ..native_fraction.measure import labels
        from ..timeradar_history_paper import PAPER
        meta=pd.read_csv(Path(PAPER)/"public_entity.csv")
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
            for row in pd.read_csv(p/"metrics.csv").query("name=='Z'").to_dict("records"):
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
    counts={}
    for j in manifest:
        lock=ROOT/"queue"/(j["id"]+".lock")
        if Path(j["output"]).exists():state="completed"
        elif (ROOT/"queue"/(j["id"]+".failed.json")).exists():state="failed"
        elif lock.exists():
            claim=json.loads(lock.read_text())
            state="phase_wait" if any(k.startswith("guard_for_") for k in claim) else "running"
        else:state="pending"
        key=(j["kind"],j.get("mode",j.get("stage")),state)
        counts[key]=counts.get(key,0)+1
    scope=[dict(kind=k[0],mode=k[1],status=k[2],count=v) for k,v in counts.items()]
    pd.DataFrame(scope).to_csv(pub/"scope.csv",index=False)
    completed=[]
    for p in (ROOT/"queue").glob("*.completed.json"):
        record=json.loads(p.read_text());record["job"]=p.name.removesuffix(".completed.json")
        completed.append(record)
    if completed:
        pd.DataFrame(completed).to_csv(pub/"compute.csv",index=False)
    write(pub/"status.json",dict(source_phases_done=len(source),adaptations_done=len(adapt),
          sealed_banks=len(paths),measured_banks=len(paths),mechanisms=len(mechanisms),
          scientific_effect="not inferred from completeness",development_exposure=True))
    print(json.dumps(dict(sealed_banks=len(paths),new_metrics=len(pending),source_phases=len(source))),flush=True)
