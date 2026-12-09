"""Collect sealed repeat banks and build three matched experiment tables."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .external_comparison import sha
from .range_restoration_results import EXTERNAL, score_metrics, train_rights
from .retained_results import METRICS, table
from .target_component_results import read

DOCS = EXTERNAL.parent / "range_restoration" / "confirmation"
SEEDS = (2025, 2026, 2027)
COMPARATORS = ("A", "B", "D", "E", "F", "G")
NAMES = dict(A="Complete MMA, matched eval training", B="Additive reading",
             C="Complete range-restored reading", D="Range, fixed time",
             E="Range, fixed Fourier", F="Range, own variable", G="Range, zero lag")


def frame(path):
    return pd.read_csv(path, float_precision="round_trip")


def permutation_metrics(args):
    from ..native_fraction.measure import labels
    from .external_common_axis import subset_metrics

    path, axes, common = args
    meta = read(path / "receipt.json")
    task = meta["task"]
    a,b = meta["input"]["panels"]["query"]
    y = labels(task)
    assert axes[(task,"query")] == (a,b,int(y[a:b].sum()))
    with np.load(path/"scores.npz") as z:
        s = z["Z_query"]
        idx = np.arange(a,b)
        results = {}
        rows = []
        for axis,(lo,hi) in (("original",(a,b)),("CATCH_common",common[(task,"query")])):
            if (lo,hi) not in results:
                results[lo,hi] = subset_metrics(idx,s,y,lo,hi)
            rows.append(dict(task=task,axis=axis,seed=2025,start=lo,stop=hi,bank=meta["bank"],
                             reference_bank=meta["reference_bank"],**results[lo,hi]))
    return rows


def collect(axis_path,common_path,wait):
    from .data import write
    from .range_confirmation import ARCHIVED, ROOT, ConfirmationRun, job_name, jobs
    from .range_restoration import ROOT as ARCHIVE

    start=time.perf_counter()
    queue=ROOT/"queue"
    raw=tuple(jobs())
    assert len(raw)==738
    if wait:
        while not all(p.exists() and (queue/(job_name(j)+".run.json")).exists() for j,p,_ in raw):
            failures=sorted(p.name for p in queue.glob("*.failed.json"))
            if failures:
                raise RuntimeError(f"Resolve the failed fixed jobs before collection: {failures}")
            time.sleep(30)
    preflight=read(ROOT/"preflight.json")
    archive_identity=read(ARCHIVE/"published"/"identity.json")
    old=frame(ARCHIVE/"published"/"entity.csv")
    assert len(old)==904 and old.seed.eq(2025).all()
    identity, timings, score_paths, perm_paths, mechanism_frames = {}, [], [], [], []
    actual_scores=set()
    checkpoint_sha=cache(sha)
    for (kind,seed,arm,mode,task),path,_ in raw:
        name=job_name((kind,seed,arm,mode,task))
        run=ConfirmationRun(seed)
        witness=read(queue/(name+".run.json"))
        assert witness["returncode"]==0 and witness["produced"]
        timings.append({k:v for k,v in witness.items() if k!="pid"})
        meta=read(path)
        if kind=="fit":
            assert meta["seed"]==seed and meta["arm"]==arm
            if mode=="source":
                assert meta["plan"]==preflight["source"][str(seed)]["plan"]
                assert meta["steps"]==4000 and meta["selected"] in range(0,4001,200)
                assert checkpoint_sha(Path(meta["parent"]))==preflight["source"][str(seed)]["warm"]
                assert meta["selected_sha"]==checkpoint_sha(run.checkpoint(arm,"Z"))
            else:
                assert meta["plan"]==preflight["adapt_plan"] and meta["task"]==task and meta["mode"]==mode
                assert meta["steps"]==(2000 if mode=="U" else 240) and not meta["target_labels_read"]
                assert meta["reference_z"]==preflight["anchors"][arm]["Z"]
                assert meta["checkpoint"]==checkpoint_sha(run.checkpoint(arm,mode,task))
                support = preflight["cohort"][task].get("support") if mode!="U" else None
                assert meta["support_qualification"]==support
                if mode in ("F","normal_support"):
                    assert meta["rank_scale"]==preflight["anchors"][arm]["rank_scale"]
        elif kind=="score":
            assert meta["seed"]==seed and meta["task"]==task and meta["parent"]==checkpoint_sha(run.checkpoint(arm,mode,task))
            assert meta["window"]==192 and meta["mask_pairs"]==5 and set(meta["input"]["panels"])==(
                {"public","query"} if mode=="Z" else {"query"})
            if mode=="S":
                assert meta["parent"]==preflight["anchors"][arm]["S"]
            score_paths.append(path.parent)
            actual_scores.add((seed,arm,task,mode))
        elif kind=="permute":
            native=read(ARCHIVED.bank("C",task,"Z")/"receipt.json")
            assert meta["legacy_witness_max"]==0 and meta["native_reference_witness_max"]<2e-6
            assert meta["reference_bank"]==native["bank"] and meta["parent"]==native["parent"]
            assert meta["bank"]==sha(path.with_name("scores.npz"))
            perm_paths.append(path.parent)
        else:
            assert meta["checkpoint"]==checkpoint_sha(run.checkpoint(arm,"Z"))
            assert meta["scores"]==sha(path.with_name("scores.npz"))
            f=frame(path.with_name("metrics.csv"))
            assert len(f)==120
            mechanism_frames.append(f.assign(seed=seed,arm=arm))
        identity[name]=meta
    assert len(score_paths)==582 and len(perm_paths)==30 and len(mechanism_frames)==6
    assert len(actual_scores)==582
    prior_mechanism=frame(ARCHIVE/"published"/"mechanism.csv")
    prior_mechanism=prior_mechanism[prior_mechanism["mode"].eq("Z")&prior_mechanism.arm.isin(("A","B","C"))]
    assert len(prior_mechanism)==360
    mechanism_frames.append(prior_mechanism.assign(seed=2025).drop(columns=["mode","task"]))
    axes={(r.task,r.panel):(r.start,r.stop,r.positives) for r in frame(axis_path).itertuples()}
    common={(r.task,r.panel):(r.common_start,r.common_stop) for r in frame(common_path).itertuples()}
    assert sha(axis_path)==archive_identity["axes"] and sha(common_path)==archive_identity["common_axes"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        new=pd.DataFrame([row for group in pool.map(score_metrics,[(p,axes,common) for p in score_paths]) for row in group])
        perm=pd.DataFrame([row for group in pool.map(permutation_metrics,[(p,axes,common) for p in perm_paths]) for row in group])
    new["domain"]=new.task.where(~new.task.str.startswith("machine-"),"SMD")
    new["training"]=new["mode"].map(train_rights)
    entity=pd.concat([old,new],ignore_index=True)
    assert len(entity)==2908 and not entity.duplicated(["seed","task","arm","mode","axis","panel"]).any()
    assert entity.AP_ROC_check.max()<1e-10 and perm.AP_ROC_check.max()<1e-10
    baseline=old[old.arm.eq("C")&old.panel.eq("query")&old["mode"].eq("Z")]
    perm=perm.merge(baseline[["task","axis","bank",*METRICS]],left_on=["task","axis","reference_bank"],
        right_on=["task","axis","bank"],validate="one_to_one",suffixes=("","_native"))
    assert len(perm)==60
    for m in METRICS:
        perm[m+"_delta"]=perm[m]-perm[m+"_native"]
    dest=ROOT/"published"
    dest.mkdir(exist_ok=True)
    cohort=pd.DataFrame([dict(task=name,**meta) for name,meta in preflight["cohort"].items()])
    cohort["F_status"]=np.where(cohort.eligible,"Original eligible task","NA, original support qualification insufficient")
    for name,data in (("entity",entity),("mechanism",pd.concat(mechanism_frames,ignore_index=True)),
                      ("permutation",perm),("cohort",cohort),("timing",pd.DataFrame(timings))):
        data.to_csv(dest/(name+".csv"),index=False)
    write(dest/"identity.json",dict(preflight=preflight,new_jobs=identity,axis=sha(axis_path),
          common_axis=sha(common_path),reused_entity=sha(ARCHIVE/"published"/"entity.csv"),
          reused_identity=sha(ARCHIVE/"published"/"identity.json"),collection_seconds=time.perf_counter()-start))


def summarize_public(entity,axis):
    one=entity[entity.axis.eq(axis)&entity.panel.eq("public")&entity["mode"].eq("Z")]
    grouped=one.groupby(["domain","arm","seed"],as_index=False)
    means=grouped[METRICS].mean()
    means["entities"]=grouped.size()["size"]
    assert means.loc[means.domain.eq("SMD"),"entities"].eq(28).all()
    assert len(means)==63 and set(means.seed)==set(SEEDS)
    all_=means.groupby(["domain","arm"],as_index=False)
    summary=all_[METRICS].mean()
    sds=all_[METRICS].std(ddof=1).add_suffix("_sd")
    summary=summary.join(sds.drop(columns=["domain_sd","arm_sd"]))
    summary["training_seeds"]=3
    summary["entities"]=all_["entities"].first()["entities"]
    summary["model"]=summary.arm.map(NAMES)
    summary["mode"]="Z"
    summary["training"]="Normal TEP+HAI source; archived target preprocessing"
    summary["context"]="W192/P16, common channel, five masks"
    summary["availability"]="Window endpoint"
    by_seed=means.pivot(index=["domain","seed"],columns="arm",values=METRICS)
    device=one.pivot(index=["domain","task","seed"],columns="arm",values=METRICS)
    diffs,device_diffs=[],[]
    for arm in COMPARATORS:
        delta=pd.DataFrame({m:by_seed[m]["C"]-by_seed[m][arm] for m in METRICS}).reset_index()
        diff=pd.DataFrame({m:device[m]["C"]-device[m][arm] for m in METRICS}).reset_index()
        diffs.append(delta.assign(contrast="C minus "+arm))
        device_diffs.append(diff.assign(contrast="C minus "+arm))
    return summary,pd.concat(diffs,ignore_index=True),pd.concat(device_diffs,ignore_index=True)


def distributions(device_diffs,group):
    rows=[]
    for tags,part in device_diffs.groupby(group):
        for m in METRICS:
            values=part[m]
            positive=values.clip(lower=0.)
            rows.append(dict(**dict(zip(group,tags,strict=True)),metric=m,devices=len(values),
                mean=values.mean(),median=values.median(),wins=int(values.gt(0).sum()),
                ties=int(values.eq(0).sum()),losses=int(values.lt(0).sum()),
                max_positive_share=positive.max()/positive.sum() if positive.sum() else np.nan))
    return rows


def query_summary(data,eligible):
    q=data[data.axis.eq("original")&data.panel.eq("query")&data.seed.eq(2025)]
    ps=q[q.task.isin(("PSM","SWAT"))&q.arm.isin(("A","B","C"))]
    smd=q[q.domain.eq("SMD")&q.arm.isin(("A","C"))]
    full=smd[smd["mode"].isin(("Z","S","U"))].assign(cohort="SMD28")
    few=smd[smd.task.isin(eligible)].assign(cohort="SMD10")
    assert len(full)==168 and len(few)==110
    joined=pd.concat([ps.assign(cohort=ps.task),full,few],ignore_index=True)
    aggregate=joined.groupby(["cohort","arm","mode","training"],as_index=False)
    summary=aggregate[METRICS].mean()
    summary["devices"]=aggregate.size()["size"]
    summary["seed"]=2025
    contrasts=[]
    for cohort,group in joined.groupby("cohort"):
        available=group.set_index(["task","arm","mode"])
        tasks=sorted(set(group.task))
        pairs=[((arm,left),(arm,right)) for arm in ("A","B","C")
               for left,right in (("U","Z"),("U","S"),("F","normal_support"))]
        pairs.extend([(("C",mode),("A",mode)) for mode in ("Z","S","U","F")])
        pairs.append((("C","F"),("C","scratch_F")))
        for (a,l),(b,r) in pairs:
            ids=[task for task in tasks if (task,a,l) in available.index and (task,b,r) in available.index]
            if not ids:
                continue
            assert ids==tasks
            for task in ids:
                contrasts.append(dict(cohort=cohort,task=task,contrast=f"{a}/{l} minus {b}/{r}",
                    **{m:available.loc[(task,a,l),m]-available.loc[(task,b,r),m] for m in METRICS}))
    return summary,pd.DataFrame(contrasts)


def publish(source,external,out):
    out.mkdir(parents=True,exist_ok=True)
    data=frame(source/"entity.csv")
    def emit(name,rows,scope):
        shown = pd.DataFrame(rows)
        for column in ("domain", "cohort"):
            if column in shown:
                shown[column] = shown[column].replace({"SWAT": "SWaT"})
        return table(out,name,shown,note=scope+" Metrics use [0,1]. QUERY labels are opened after sealing.\n\n")

    source_scope="Source A–G statistics use matched seeds 2025, 2026 and 2027. SD is over network seeds after equal-device SMD28 averaging."
    target_scope="Target learning uses network seed2025. The SMD28 and eligible SMD10 rows use distinct matched cohorts."
    device_scope="Each row summarizes paired differences across devices after averaging the three network seeds."
    mechanism_scope="Averages cover the three original mechanism banks and fixed strata for each of three network seeds."
    for axis in ("original","CATCH_common"):
        summary,pairs,devices=summarize_public(data,axis)
        refs=external if axis=="original" else external/"catch_common"
        prefix="" if axis=="original" else "common_"
        frozen=frame(refs/(prefix+"public_frozen.csv"))
        normal=frame(refs/(prefix+"public_normal.csv"))
        columns=["domain","model","mode","training","training_seeds","entities","context","availability",
                 *[name for m in METRICS for name in (m,m+"_sd")]]
        emit("table1_"+axis,pd.concat([summary,frozen,normal],ignore_index=True).reindex(columns=columns),source_scope)
        comparison=pairs.groupby(["domain","contrast"],as_index=False)
        effects=comparison[METRICS].mean().join(comparison[METRICS].std(ddof=1).add_suffix("_sd").drop(
                                               columns=["domain_sd","contrast_sd"]))
        emit("table3_structure_"+axis,effects,source_scope)
        pairs.to_csv(out/f"table3_seed_pairs_{axis}.csv",index=False)
        devices.to_csv(out/f"table3_device_pairs_{axis}.csv",index=False)
        across=devices.groupby(["domain","task","contrast"],as_index=False)[METRICS].mean()
        emit("table3_device_distribution_"+axis,distributions(across,["domain","contrast"]),device_scope)
    cohort=frame(source/"cohort.csv")
    eligible=set(cohort.loc[cohort.eligible,"task"])
    assert len(cohort)==28 and len(eligible)==10
    summary,pairs=query_summary(data,eligible)
    emit("table2_query",summary,target_scope)
    emit("table2_effects",distributions(pairs,["cohort","contrast"]),target_scope)
    pairs.to_csv(out/"table2_device_pairs.csv",index=False)
    m=frame(source/"mechanism.csv")
    m["scenario"]=np.where(m.noise.eq(.1),"platform","short_response")
    stratified=m.groupby(["arm","seed","unit","scenario","comparison"],as_index=False)[["AUC","paired_mean","win"]].mean()
    emit("table3_mechanism_by_seed",stratified,mechanism_scope)
    final=stratified.groupby(["arm","unit","scenario","comparison"],as_index=False)
    emit("table3_mechanism",final[["AUC","paired_mean","win"]].mean().join(
        final[["AUC","paired_mean","win"]].std(ddof=1).add_suffix("_sd").drop(
            columns=["arm_sd","unit_sd","scenario_sd","comparison_sd"])),mechanism_scope)
    p=frame(source/"permutation.csv")
    p["domain"]=p.task.where(~p.task.str.startswith("machine-"),"SMD")
    cols=[*METRICS,*[m+"_native" for m in METRICS],*[m+"_delta" for m in METRICS]]
    emit("table3_legal_value",p.groupby(["domain","axis"],as_index=False)[cols].mean(),
         "Fixed value-only intervention on the complete seed2025 QUERY axes. Delta is permuted minus native.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="action",required=True)
    co=actions.add_parser("collect")
    co.add_argument("--axis",type=Path,default=EXTERNAL/"axis_registry.csv")
    co.add_argument("--common",type=Path,default=EXTERNAL/"catch_common"/"planned_catch_axes.csv")
    co.add_argument("--wait",action="store_true")
    pu=actions.add_parser("publish")
    pu.add_argument("--source",type=Path,default=DOCS/"sealed")
    pu.add_argument("--external",type=Path,default=EXTERNAL)
    pu.add_argument("--output",type=Path,default=DOCS/"tables")
    a=parser.parse_args()
    if a.action=="collect":
        collect(a.axis,a.common,a.wait)
    else:
        publish(a.source,a.external,a.output)
