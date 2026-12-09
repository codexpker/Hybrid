"""Post-seal, label-side evaluation of the fixed source-increment rule.

This module cannot train, choose a checkpoint, alter a score, or shorten an axis.
All sixty new QUERY banks and all thirty-one mechanism receipts must exist
before target labels are imported. Historical references keep their own rights.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .external_comparison import sha as digest

# CSV-only publication must not import private source/model dependencies.
# Numerical collection resolves the existing data API only when it is used.
ROOT = Path("results/lag_masked_v1")

def Target(task):
    from .data import Target as resolve
    return resolve(task)

def tasks():
    from .data import tasks as resolve
    return resolve()

def write(path, value):
    from .data import write as resolve
    return resolve(path, value)

R = ROOT.parent / "lag_masked_retained_increment_v1"
SEED = 2025
METRICS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
CONTRASTS = [("retained_U", "source_Z"), ("retained_U", "retained_S"),
             ("retained_U", "old_full_U"), ("retained_U", "base_U")]


def table(output, name, rows, *, note=None):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(output / (name + ".csv"), index=False)
    show = frame.copy()
    for key in ("task", "domain"):
        if key in show:
            show[key] = show[key].replace({"SWAT": "SWaT"})
    show = show.rename(columns={"ROC_AUC": "ROC-AUC", "VUS_PR": "VUS-PR", "VUS_ROC": "VUS-ROC"})
    if note is None:
        note = ("Absolute metrics use [0,1]. New and strict paired results use only network seed2025; "
                "no training-seed SD is invented. SMD averages all28 device metrics equally. "
                "Device dispersion is not seed dispersion. QUERY labels are post-seal explanation only.\n\n")
    (output / (name + ".md")).write_text(note + show.to_markdown(index=False, floatfmt=".6f") + "\n", encoding="utf-8")
    latex = "% " + note.strip().replace("\n", " ") + "\n" + show.to_latex(
        index=False, escape=True, float_format=lambda value: f"{value:.6f}")
    (output / (name + ".tex")).write_text(
        "\n".join(line.rstrip() for line in latex.splitlines()) + "\n", encoding="utf-8")
    return frame


def endpoints():
    return [("U", task) for task in tasks()] + [("S", None)]


def model_folder(mode, task):
    return R / "models" / str(SEED) / "full" / (mode + ("_" + task if task else ""))


def bank_folder(task, model):
    if model.startswith("retained_"):
        return R / "banks" / str(SEED) / "full" / task / model.rsplit("_", 1)[1]
    if model.startswith("freeze_read_"):
        return ROOT.parent / "lag_masked_read_frozen_v1" / "banks" / str(SEED) / "full" / task / model.rsplit("_", 1)[1]
    arm = "base" if model.startswith("base_") else "full"
    return ROOT / "banks" / str(SEED) / arm / task / model.rsplit("_", 1)[1]


def seal():
    target_tasks = tasks()
    assert len(target_tasks) == 30 and len([x for x in target_tasks if x.startswith("machine-")]) == 28
    required = [R / "banks" / str(SEED) / "full" / task / mode / "receipt.json"
                for task in target_tasks for mode in ("U", "S")]
    mechanisms = [R / "mechanisms" / str(SEED) / "full" /
                  (mode + ("_" + task if task else "")) / "receipt.json" for mode, task in endpoints()]
    missing = [str(path) for path in required + mechanisms if not path.is_file()]
    missing += [str(model_folder(mode, task) / "done.json") for mode, task in endpoints()
                if not (model_folder(mode, task) / "done.json").is_file()]
    assert not missing, "Final evaluation waits for every fixed endpoint/bank/mechanism seal: " + str(missing)
    identities = []
    plans = set()
    source = ROOT / "models" / str(SEED) / "full" / "source" / "selected.pt"
    source_sha = digest(source)
    for mode, task in endpoints():
        folder = model_folder(mode, task)
        done = json.loads((folder / "done.json").read_text())
        assert done["steps"] == 2000 and done["seed"] == SEED
        assert done["mode"] == mode and done["task"] == task
        assert done["reference_z"] == source_sha
        assert digest(folder / "final.pt") == done["checkpoint"]
        assert not done.get("target_labels_read", False)
        prior = ROOT / "models" / str(SEED) / "full" / (mode + ("_" + task if task else ""))
        old = json.loads((prior / "done.json").read_text())
        assert old["reference_z"] == done["reference_z"] and old["plan"] == done["plan"]
        plans.add(done["plan"])
        witness = folder / "retained_witness.json"
        assert witness.is_file(), str(witness)
        proof = json.loads(witness.read_text())
        assert proof["source_sha256"] == source_sha
        assert proof["teacher_before"] == proof["teacher_after"] and proof["teacher_unchanged"]
        assert proof["teacher_gradients_none"] and proof["teacher_excluded_from_optimizer"]
        assert proof["fixed_panel_increment_max_error"] == 0
        assert proof["initial_student_and_teacher_exact_source"] and proof["fresh_adam"]
        assert np.isfinite(proof["zero_step_score_max_error"]) and proof["zero_step_score_max_error"] >= 0
        assert all(proof["student_update_l2"][group] > 0 for group in ("encoder", "head"))
        assert proof["target_forward_absent"] == (mode == "S") and proof["steps"] == 2000
        identities.append(dict(endpoint=folder.name, **done, witness=proof,
                               witness_sha256=digest(witness)))
    assert len(plans) == 1, "U and shared S must use one source exposure plan"
    for receipt in required:
        cfg = json.loads(receipt.read_text())
        assert cfg["seed"] == SEED and digest(receipt.with_name("scores.npz")) == cfg["bank"]
        target = Target(cfg["task"])
        assert cfg["input"]["numeric"] == target.identity["numeric"]
        assert cfg["input"]["panels"] == {"query": target.panels["query"]}
        mode = receipt.parent.name
        done = next(x for x in identities if x["mode"] == mode and x["task"] == (None if mode == "S" else cfg["task"]))
        assert cfg["parent"] == done["checkpoint"]
    return required, mechanisms, identities


def read_scores(task, model):
    folder = bank_folder(task, model)
    cfg = json.loads((folder / "receipt.json").read_text())
    assert digest(folder / "scores.npz") == cfg["bank"]
    t = Target(task)
    lo, hi = t.panels["query"]
    assert cfg["input"]["panels"]["query"] == [lo, hi]
    assert cfg["input"]["numeric"] == t.identity["numeric"]
    stage = model.rsplit("_", 1)[1]
    with np.load(folder / "scores.npz") as bank:
        score = bank[stage + "_query"].astype(np.float64)
    assert len(score) == hi-lo and np.isfinite(score).all()
    return score


def absolute(entity):
    rows = []
    copy = entity.copy()
    copy["domain"] = copy.task.where(~copy.task.str.startswith("machine-"), "SMD")
    for (domain, model), group in copy.groupby(["domain", "model"], sort=True):
        expected = 28 if domain == "SMD" else 1
        assert group.task.nunique() == expected and len(group) == expected
        rows.append(dict(domain=domain, model=model, training_seed=SEED, devices=expected,
                         permission=group.permission.iloc[0], panel="Original isolated QUERY",
                         context="W192/P16; five complementary mask pairs", availability="Window endpoint t",
                         **{key: group[key].mean() for key in METRICS}))
    return pd.DataFrame(rows)


def paired(entity):
    rows = []
    for task, group in entity.groupby("task", sort=True):
        q = group.set_index("model")
        for left, right in CONTRASTS:
            assert tuple(q.loc[left, ["start", "stop", "positives"]]) == tuple(q.loc[right, ["start", "stop", "positives"]])
            rows.append(dict(task=task, contrast=left+" - "+right, seed=SEED,
                points=int(q.loc[left, "stop"]-q.loc[left, "start"]), positives=int(q.loc[left, "positives"]),
                **{key: float(q.loc[left, key]-q.loc[right, key]) for key in METRICS}))
    return pd.DataFrame(rows)


def smd_distribution(pairs):
    rows = []
    smd = pairs[pairs.task.str.startswith("machine-")]
    for contrast, g in smd.groupby("contrast", sort=True):
        assert len(g) == g.task.nunique() == 28
        for metric in METRICS:
            d = g[metric].to_numpy()
            positive = np.maximum(d, 0)
            ordering = np.argsort(-positive)
            absolute_order = np.argsort(-np.abs(d))
            rows.append(dict(contrast=contrast, metric=metric, devices=28, mean=float(d.mean()),
                median=float(np.median(d)), min=float(d.min()), max=float(d.max()),
                wins=int((d>1e-12).sum()), ties=int((np.abs(d)<=1e-12).sum()), losses=int((d < -1e-12).sum()),
                positive_gain_sum=float(positive.sum()),
                top3_positive_gain_share=(float(positive[ordering[:3]].sum()/positive.sum()) if positive.sum()>0 else np.nan),
                top3_positive_devices=",".join(g.task.iloc[ordering[:3][positive[ordering[:3]]>0]].tolist()),
                top3_absolute_change_share=(float(np.abs(d[absolute_order[:3]]).sum()/np.abs(d).sum()) if np.abs(d).sum()>0 else np.nan)))
    return rows


def rank_explanations(entity):
    # Labels are imported here only after collect() verifies every new seal.
    from ..native_fraction.measure import labels
    from .attribution_analysis import events
    distribution, event_rows, effects, event_pairs = [], [], [], []
    for task, q in entity.groupby("task", sort=True):
        target = Target(task)
        lo, hi = target.panels["query"]
        ends = np.arange(lo, hi)
        truth = labels(task)>0
        y = truth[lo:hi]
        cumulative = np.r_[0, np.cumsum(truth)]
        clean = cumulative[ends+1]-cumulative[ends-191] == 0
        groups = dict(event_endpoint=y, full_192_normal=clean,
                      normal_endpoint_event_overlap=(~y)&(~clean))
        scores, ranks = {}, {}
        task_events = events(truth)
        for model in q.model:
            s = read_scores(task, model)
            rank = rankdata(s, method="average")/len(s)
            scores[model], ranks[model] = s, rank
            for group, at in groups.items():
                if not at.any():
                    distribution.append(dict(task=task, model=model, group=group, count=0,
                        mean=np.nan, median=np.nan, q95=np.nan, q99=np.nan, q999=np.nan, rank_mean=np.nan))
                    continue
                v = s[at]
                quantiles = np.quantile(v, [.5, .95, .99, .999])
                distribution.append(dict(task=task, model=model, group=group, count=int(at.sum()),
                    mean=float(v.mean()), median=quantiles[0], q95=quantiles[1], q99=quantiles[2],
                    q999=quantiles[3], rank_mean=float(rank[at].mean())))
            for event, (a, b) in enumerate(task_events):
                at = (ends>=a)&(ends<b)
                if at.any():
                    event_rows.append(dict(task=task, model=model, event=event, start=int(a), stop=int(b),
                        query_points=int(at.sum()), score_mean=float(s[at].mean()),
                        score_median=float(np.median(s[at])), rank_mean=float(rank[at].mean())))
        for left, right in CONTRASTS:
            ds, dr = scores[left]-scores[right], ranks[left]-ranks[right]
            for group, at in groups.items():
                if at.any():
                    effects.append(dict(task=task, contrast=left+" - "+right, group=group, count=int(at.sum()),
                        score_change_mean=float(ds[at].mean()), rank_change_mean=float(dr[at].mean()),
                        rank_decrease_fraction=float((dr[at]<0).mean())))
            for event, (a,b) in enumerate(task_events):
                at = (ends>=a)&(ends<b)
                if at.any():
                    event_pairs.append(dict(task=task, contrast=left+" - "+right, event=event,
                        start=int(a),stop=int(b),query_points=int(at.sum()),
                        score_change_mean=float(ds[at].mean()),rank_change_mean=float(dr[at].mean())))
    return distribution,event_rows,effects,event_pairs


def mechanism_tables(receipts):
    rows = []
    for path in receipts:
        cfg = json.loads(path.read_text())
        assert digest(path.with_name("scores.npz")) == cfg["scores"]
        t = pd.read_csv(path.with_name("metrics.csv"))
        t["model"] = "retained_"+path.parent.name
        rows.append(t)
    for arm in ("base", "full"):
        for name in ["Z", "S"]+["U_"+task for task in tasks()]:
            folder = ROOT / "mechanisms" / str(SEED) / arm / name
            if not (folder/"receipt.json").exists():
                continue  # Historical mechanism scope is not silently expanded.
            cfg = json.loads((folder/"receipt.json").read_text())
            assert digest(folder/"scores.npz") == cfg["scores"]
            t = pd.read_csv(folder/"metrics.csv")
            t["model"] = "old_"+arm+"_"+name
            rows.append(t)
    all_rows = pd.concat(rows, ignore_index=True)
    # The fixed regime() platform and generate() lag/weak records both use
    # the literal 'propagated-clean'. They are different counterexamples.
    # Existing bank registration fixes their noise values; do not pool them.
    assert all_rows.noise.isin([.04,.4,.1]).all()
    all_rows["family"] = np.where(all_rows.noise.eq(.1),"platform","lag_weak")
    keys = ["model", "bank", "family", "comparison", "unit"]
    summary = all_rows.groupby(keys, dropna=False, sort=True).agg(
        strata=("AUC", "size"), AUC=("AUC", "mean"), paired_mean=("paired_mean", "mean"),
        mean_stratum_paired_median=("paired_median", "mean"), win=("win", "mean")).reset_index()
    return all_rows, summary


def collect(output=None, workers=6, external=None):
    start = time.perf_counter()
    required, mechanism_receipts, identities = seal()
    output = Path(output) if output else R/"published"
    output.mkdir(parents=True, exist_ok=True)
    # This is the first target-label import; every requested new bank is sealed.
    from ..native_fraction.revision_metrics import measure
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(measure, required))
    entity, curves = [], []
    refs = [("source_Z", "Archived full source Z; no target updates"),
            ("old_full_U", "Archived full-network mixed U + normal source replay"),
            ("old_full_S", "Archived full-network source continuation"),
            ("base_U", "Complete MMA mixed U + normal source replay"),
            ("retained_U", "Mixed U; student base encoder/head; frozen source reconstruction increment"),
            ("retained_S", "Source-only continuation; same student rights and source plan as retained U")]
    for task in tasks():
        for model, permission in refs:
            folder = bank_folder(task, model)
            cfg = json.loads((folder/"receipt.json").read_text())
            assert digest(folder/"scores.npz") == cfg["bank"]
            t = pd.read_csv(folder/"metrics.csv", dtype={"bank":str,"parent":str})
            t = t[t.panel.eq("query")].copy()
            assert len(t) == 1 and t.seed.eq(SEED).all()
            assert t.iloc[0]["bank"] == cfg["bank"]
            assert tuple(t.iloc[0][["start","stop"]]) == tuple(Target(task).panels["query"])
            t["model"],t["permission"] = model,permission
            entity.append(t)
    e = table(output, "entity", pd.concat(entity, ignore_index=True))
    a = table(output, "query_absolute", absolute(e))
    pairs = table(output, "paired_device", paired(e))
    pairs["domain"] = pairs.task.where(~pairs.task.str.startswith("machine-"), "SMD")
    paired_macro = pairs.groupby(["domain","contrast"], sort=True).agg(
        devices=("task","nunique"), **{m:(m,"mean") for m in METRICS}).reset_index()
    table(output,"paired_query",paired_macro)
    table(output,"smd_pair_distribution",smd_distribution(pairs))
    distributions,events,effects,event_pairs = rank_explanations(e)
    table(output,"query_distributions",distributions)
    table(output,"events",events)
    table(output,"rank_effects",effects)
    ep = table(output,"event_pairs",event_pairs)
    event_summary = ep.groupby(["task","contrast"],sort=True).agg(
        events=("event","nunique"),event_equal_mean_rank_change=("rank_change_mean","mean"),
        wins=("rank_change_mean",lambda x:int((x>1e-12).sum())),
        ties=("rank_change_mean",lambda x:int((abs(x)<=1e-12).sum())),
        losses=("rank_change_mean",lambda x:int((x < -1e-12).sum()))).reset_index()
    table(output,"event_paired_summary",event_summary)
    panel_changes=[]
    for mode,task in endpoints():
        p=model_folder(mode,task)
        for line in (p/"curve.jsonl").read_text().splitlines():
            curves.append(dict(endpoint=p.name,**json.loads(line)))
        with np.load(p/"fixed_panel_0.npz") as z, np.load(p/"fixed_panel_2000.npz") as final:
            assert set(z.files)==set(final.files)
            for key in z.files:
                change=final[key]-z[key]
                if key.endswith("Delta_Z"):
                    assert np.max(np.abs(change))==0
                panel_changes.append(dict(endpoint=p.name,quantity=key,count=change.size,
                    initial_mean=float(z[key].mean()),final_mean=float(final[key].mean()),
                    change_mean=float(change.mean()),change_RMS=float(np.sqrt(np.mean(change**2))),
                    change_max_absolute=float(np.max(np.abs(change)))))
    table(output,"curves",curves)
    table(output,"fixed_panel_changes",panel_changes)
    raw,summary=mechanism_tables(mechanism_receipts)
    table(output,"mechanism",raw)
    table(output,"mechanism_summary",summary)
    external = Path(external) if external else ROOT.parent/"lag_masked_external_comparison_v1/supplemental_entity.csv"
    if external.exists():
        from .external_comparison import aggregate_external
        ext = pd.read_csv(external,dtype={"bank_sha256":str})
        ext=ext[ext["mode"].isin(["Z","U"]) & ext.panel.eq("query")].copy()
        for row in ext.to_dict("records"):
            assert (int(row["start"]),int(row["stop"])) == tuple(Target(row["task"]).panels["query"])
            own=e[e.task.eq(row["task"]) & e.model.eq("source_Z")].iloc[0]
            assert row["positives"]==own["positives"]
        table(output,"external_query_context",aggregate_external(ext))
        ext.to_csv(output/"external_reference_entity.csv",index=False)
        write(output/"external_reference_reuse.json",dict(source=str(external),sha256=digest(external),
            operation="Previously sealed same-axis bank metrics reused with exact range and positive-count checks",
            no_new_external_forward=True,no_new_external_training=True,
            strict_architecture_source_capacity_match=False))
    costs=[]
    for path in sorted((R/"queue").glob("*.completed.json")):
        cfg=json.loads(path.read_text())
        costs.append(dict(cfg,job=path.name.removesuffix(".completed.json"),attempt_status="complete"))
    for path in sorted((R/"queue/attempt_history").glob("*.json")):
        cfg=json.loads(path.read_text())
        if "seconds" in cfg:
            costs.append(dict(cfg,attempt_status="preserved_failed_attempt",receipt=str(path)))
    table(output,"costs",costs)
    write(output/"identities.json",identities)
    checks=R/"checks.json"
    if checks.exists():write(output/"checks.json",json.loads(checks.read_text()))
    write(output/"scope.json",dict(seed=SEED,training_endpoints=31,shared_S=1,target_U=30,
        banks=60,mechanism_endpoints=31,SMD_devices=28,new_F=False,new_N=False,new_source_pretraining=False,
        strict_pair_seed=SEED,training_seed_standard_deviation="NA: one new training seed",
        query_labels_used_for_training=False,development_exposure=True,
        source_init="one fixed full source selected endpoint for all targets",
        function_swaps="Separate diagnostic readouts; not formal deployment results",
        teacher_inference_cost_included=True,job_process_seconds=sum(x.get("seconds",0.) for x in costs),
        CPU_collection_seconds=time.perf_counter()-start))
    return a,paired_macro


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["collect","render"])
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--external",type=Path)
    args=p.parse_args()
    if args.command=="render":
        if args.input is None or args.output is None:p.error("render requires --input and --output")
        args.output.mkdir(parents=True,exist_ok=True)
        for source in sorted(args.input.glob("*.csv")):
            table(args.output,source.stem,pd.read_csv(source,dtype={"bank":str,"parent":str}))
    else:collect(args.output,args.workers,args.external)


if __name__=="__main__":main()
