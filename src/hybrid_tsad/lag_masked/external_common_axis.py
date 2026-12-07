"""CPU-only CATCH coverage intersection, never a new experiment/score.

The original public/QUERY panels stay immutable. Author CATCH native inference
can omit an incomplete last window; this module intersects that deterministic
coverage with the registered panels, then remeasures EVERY included method
from sealed scalar banks. No AP is copied or used to choose the intersection.
"""
from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd

from .external_comparison import METRICS, sha, read, emit, aggregate_external


def planned_axes(output):
    from .data import Target, tasks
    rows = []
    for task in tasks():
        t = Target(task)
        width = 2048 if task == "SWAT" else 192
        # Exact original observed TEST length, not labels or a metric cutoff.
        stop = t.origin + len(t.x) // width * width
        for panel, (a, b) in t.panels.items():
            rows.append(dict(task=task, panel=panel, origin=t.origin, observations=len(t.x),
                author_width=width, planned_bank_stop=stop, original_start=a, original_stop=b,
                common_start=max(a, t.origin), common_stop=min(b, stop),
                omitted_original_tail=max(0, b-stop),
                rule="intersect original endpoint panel with native full-window coverage; no labels"))
    pd.DataFrame(rows).to_csv(Path(output) / "planned_catch_axes.csv", index=False)
    return rows


def subset_metrics(index, score, y, a, b):
    from ..native_fraction.measure import volumes
    from ..left_smd_reliability_eval import independent_check
    from sklearn.metrics import average_precision_score, roc_auc_score
    ix = np.searchsorted(index, np.arange(a, b))
    assert len(index) and ix.max() < len(index)
    assert np.array_equal(index[ix], np.arange(a, b)), (a, b)
    s = np.asarray(score[ix], dtype=np.float64)
    assert np.isfinite(s).all() and len(s) == b-a
    yy = y[a:b]
    ap, roc = average_precision_score(yy, s), roc_auc_score(yy, s)
    error = float(np.max(np.abs(np.asarray(independent_check(yy, s)) - [ap, roc])))
    assert error < 1e-10
    pr, vr = volumes(yy, s)
    return dict(AP=ap, ROC_AUC=roc, VUS_PR=pr, VUS_ROC=vr,
                points=b-a, positives=int(yy.sum()), AP_ROC_check=error)


def bank_arrays(folder):
    p = Path(folder) / "scores.npz"
    receipt = json.loads(p.with_name("receipt.json").read_text())
    expected = receipt.get("bank", receipt.get("bank_sha256"))
    assert expected and sha(p) == expected
    with np.load(p) as z:
        i, s = z["index"], z["score"]
    assert np.array_equal(i, np.arange(receipt["origin"], receipt["stop"]))
    assert not receipt.get("query_labels_used_for_training", False)
    return i, s, expected, receipt


def one(task, planned, output):
    from .data import Target, ROOT
    from ..native_fraction.measure import labels
    from ..timeradar_history_paper import PAPER, DEV
    from ..timeradar_history_paper_metrics import public_refs, past_bank, shard_bank, PERMISSION, TIMING
    t = Target(task)
    w = Path.cwd()
    catch_folder = Path("results/lag_masked_external_v1/CATCH") / task / "2025"
    if task != "PSM" and not (catch_folder / "receipt.json").exists():
        return [], dict(task=task, status="waiting_for_registered_CATCH_training_or_scoring",
                        common_metrics_complete=False)
    # Historical native helpers only read sealed banks, never run a model.
    # The archive helper asserts its own historical (already tail-clipped)
    # public axis while loading banks. That axis is not the current protocol.
    # Retain the helper's assertion; reslice the returned full banks below to
    # the separately registered CATCH intersection for EVERY included method.
    from ..timeradar_history_paper import scoring_input
    _, _, archive_span = scoring_input(w, task, "public")
    refs, missing = public_refs(w, w/PAPER, task, labels(task), np.arange(*archive_span))
    refs = {key: val for key, val in refs.items() if key[0] in ("LEFT", "DADA", "TimeRCD", "CATCH", "PCA")}
    if task != "PSM":
        # Archive helpers may later admit extra legacy seeds/banks. None can
        # silently join the newly registered SWaT/SMD cohort or its coverage.
        # PSM deliberately keeps its already sealed three-seed CATCH cohort.
        refs = {key: val for key, val in refs.items() if key[0] not in ("CATCH", "PCA")}
        i, s, h, receipt = bank_arrays(catch_folder)
        assert receipt["input"]["numeric"] == t.identity["numeric"]
        width = int(receipt.get("width", 2048 if task == "SWAT" else 192))
        assert width == (2048 if task == "SWAT" else 192)
        assert int(i[0]) == t.origin
        expected_stop = t.origin + len(t.x)//width*width
        assert int(i[-1])+1 == expected_stop
        refs["CATCH", 2025] = i, s, h
        i, s, h, pca_receipt = bank_arrays(Path("results/lag_masked_external_v1/PCA")/task)
        assert pca_receipt["input"]["numeric"] == t.identity["numeric"]
        refs["PCA", None] = i, s, h
        assert {key for key in refs if key[0] in ("CATCH", "PCA")} == {("CATCH", 2025), ("PCA", None)}
    # PSM uses its already admitted three native CATCH banks unchanged.
    catch = [v for k,v in refs.items() if k[0] == "CATCH"]
    assert catch
    native_first = max(int(v[0][0]) for v in catch)
    native_stop = min(int(v[0][-1])+1 for v in catch)
    bounds = {p:(max(a,native_first),min(b,native_stop)) for p,(a,b) in t.panels.items()}
    for p, (a,b) in bounds.items():
        q = next(x for x in planned if x["task"] == task and x["panel"] == p)
        assert (a,b) == (q["common_start"],q["common_stop"]), (task,p,a,b,q)
        assert a < b
    y = labels(task)
    rows = []
    exclusions = []

    def add(method, mode, seed, panel, i, s, h, permission, context, timing, source,
            seed_scope="Registered network seed; no target-label selection"):
        a,b = bounds[panel]
        rows.append(dict(task=task,method=method,mode=mode,seed=seed,panel=panel,
            axis="Author-CATCH coverage intersection; original panel separately retained",
            start=a,stop=b,original_start=t.panels[panel][0],original_stop=t.panels[panel][1],
            bank_sha256=h,bank_source=str(source),permission=permission,context=context,
            timing=timing,seed_scope=seed_scope,**subset_metrics(i,s,y,a,b)))

    for (name, sd),(i,s,h) in refs.items():
        if name == "PCA":sd=None
        for panel in bounds:
            a, b = bounds[panel]
            if int(i[0]) > a or int(i[-1])+1 < b:
                # DADA's archived SMD native W100 bank omits a tail that is
                # outside the original public panel but inside QUERY. Never
                # pad/copy its AP or shorten the registered QUERY for it.
                assert panel == "query" and name == "DADA", (task,name,panel,a,b,i[0],i[-1])
                exclusions.append(dict(task=task,method=name,panel=panel,
                    required_start=a,required_stop=b,bank_start=int(i[0]),bank_stop=int(i[-1])+1,
                    reason="Archived native bank does not cover registered QUERY intersection; public result retained"))
                continue
            add("TimeRadar (official pretrained)" if name == "official" else name,
                "Frozen pretrained" if name in ("DADA", "TimeRCD") else "Target-normal training",
                sd,panel,i,s,h,
                "Author normal-training chronological80/20 FIT/SELECT; native FIT-only scaler" if name=="CATCH" and task!="PSM" else PERMISSION[name],
                (f"W{2048 if task=='SWAT' else 192}; author real-data CATCH config" if name=="CATCH" else
                 "Pointwise normal FIT PCA" if name=="PCA" else
                 "W192; native target-trained LEFT" if name=="LEFT" else
                 "W100 official DADA" if name=="DADA" else "W5000 official TimeRCD"),
                ("Retrospective; containing native CATCH window end" if name=="CATCH" else TIMING[name]),
                "Pinned author / archive helper; bank SHA verified before access",
                "One deterministic FIT; no stochastic seed" if name=="PCA" else
                "One official checkpoint; upstream seed unspecified" if name in ("DADA","TimeRCD") else
                "Archived PSM CATCH training seeds0/1/2" if name=="CATCH" and task=="PSM" else
                "Registered training seed2025")
    # Official TimeRadar is stored together with the old native readout for the dual domain.
    i,s,h = (past_bank(w/DEV,task,"native","Z","official") if task in ("PSM","SWAT") else
             shard_bank(w/PAPER,task,"official","public"))
    for panel in bounds:
        add("TimeRadar (official pretrained)","Frozen pretrained",0,panel,i,s,h,
            PERMISSION["official"],"W100; B1/norm0; terminal V","Causal endpoint t",
            "Pinned official TimeRadar sealed bank","One official checkpoint; upstream seed unspecified")
    for seed in (2025,2026,2027):
        for arm in ("base","full"):
            for mode in ("Z","N","scratch_N","U","S"):
                folder = ROOT/"banks"/str(seed)/arm/task/mode
                cfg = json.loads((folder/"receipt.json").read_text())
                assert cfg["input"]["numeric"] == t.identity["numeric"]
                assert sha(folder/"scores.npz") == cfg["bank"]
                with np.load(folder/"scores.npz") as z:
                    for panel in bounds:
                        key = mode+"_"+panel
                        if key not in z:continue
                        a0,b0 = cfg["input"]["panels"][panel]
                        assert (a0,b0) == tuple(t.panels[panel])
                        add("Complete MMA (project protocol)" if arm=="base" else "Lag-aligned fractional masked",
                            {"Z":"Z","N":"N: source initialization","scratch_N":"N: random initialization",
                             "U":"U: ordinary replay","S":"S: source continuation"}[mode],
                            seed,panel,np.arange(a0,b0),z[key],cfg["bank"],
                            "Normal TEP+HAI source; target scaler" if mode=="Z" else
                            "Known-normal target FIT + normal source replay" if mode in ("N","scratch_N") else
                            "Mixed U-FIT + normal source replay" if mode=="U" else "Normal source only continuation",
                            "W192/P16; d64/e3; five fixed complementary mask pairs","Causal endpoint t",folder/"scores.npz")
    # Existing mixed native/LEFT references must also be resliced; never copy their old QUERY metric.
    supplement = Path("results/lag_masked_external_comparison_v1/supplemental_entity.csv")
    if supplement.exists():
        extra = read(supplement)
        extra = extra[extra.task.eq(task) & ~extra["mode"].eq("F")]
        for item in extra.to_dict("records"):
            p = Path(item["bank_path"])
            assert sha(p) == item["bank_sha256"]
            with np.load(p) as z:
                add(item["method"],item["mode"],item["seed"],"query",z["index"],z["score"],
                    item["bank_sha256"],item["permission"],item["context"],item["timing"],p,item["seed_scope"])
    dest = Path(output)/"entities"/(task+".csv")
    dest.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(dest,index=False)
    return rows, dict(task=task,status="complete",common_metrics_complete=True,
        public_original=t.panels["public"],query_original=t.panels["query"],
        public_common=list(bounds["public"]),query_common=list(bounds["query"]),
        catch_bank_sha256=[x[2] for x in catch],metric_rows=len(rows),
        no_new_forward=True,no_new_training=True,coverage_exclusions=exclusions)


def build(output):
    output=Path(output)
    paths=sorted((output/"entities").glob("*.csv"))
    if not paths:return
    t=pd.concat([read(p) for p in paths],ignore_index=True)
    assert not t.duplicated(["task","method","mode","seed","panel"]).any()
    t.to_csv(output/"common_entity.csv",index=False)
    summary=aggregate_external(t)
    summary["runs"]=summary.training_seeds.where(summary.training_seeds.gt(0),1)
    upstream=summary.model.isin(["TimeRadar (official pretrained)","TimeRCD","DADA"])
    summary.loc[upstream,"training_seeds"]=np.nan
    cols=["domain","model","mode","training","entities","runs","training_seeds",*METRICS]
    for name, subset in [
        ("common_public_normal",summary[summary.panel.eq("public") & ~summary["mode"].isin(["Z","Frozen pretrained"])]),
        ("common_public_frozen",summary[summary.panel.eq("public") & summary["mode"].isin(["Z","Frozen pretrained"])]),
        ("common_query",summary[summary.panel.eq("query")])]:
        emit(output,name,subset.sort_values(["domain","model","mode"]),cols)
        emit(output,name+"_permissions",subset[[k for k in ["domain","model","mode","entities","runs","training_seeds",
             "complete_seeds","seed_scope","training","context","availability","axis"] if k in subset]])


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    p.add_argument("--plan-only",action="store_true");p.add_argument("--task",action="append")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    planned=planned_axes(a.output)
    if a.plan_only:return
    start=time.perf_counter();progress=[]
    from .data import tasks
    for task in a.task or tasks():
        dest=a.output/"entities"/(task+".csv")
        witness=a.output/"entities"/(task+".json")
        if dest.exists() and witness.exists():
            record=json.loads(witness.read_text())
            assert sha(dest)==record["entity_sha256"]
            progress.append(record);continue
        rows,record=one(task,planned,a.output)
        if rows:
            record["entity_sha256"]=sha(dest)
            witness.write_text(json.dumps(record,indent=2),encoding="utf-8")
        progress.append(record)
        print(json.dumps(record),flush=True)
    pd.DataFrame(progress).to_csv(a.output/"progress.csv",index=False)
    build(a.output)
    (a.output/"collection.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,
        complete_tasks=sum(x["common_metrics_complete"] for x in progress),
        registered_tasks=30,no_axis_selection_by_metrics=True,no_training=True,no_forward=True,
        code_sha256=sha(__file__), planned_axes_sha256=sha(a.output/"planned_catch_axes.csv")),indent=2),encoding="utf-8")


if __name__=="__main__":main()
