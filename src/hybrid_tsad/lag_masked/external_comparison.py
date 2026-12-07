"""Permission-separated external tables and sealed-bank CPU reuse.

This module never trains, changes scores, or chooses a model. ``build`` uses
published full-precision CSVs. ``reuse`` verifies retained bank identities,
then evaluates compatible native TimeRadar / archived LEFT U banks on the
ALREADY frozen lag_masked QUERY endpoints, using the pinned metric code.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd

METRICS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(path, dtype={k: str for k in
        ["bank", "bank_sha256", "sha256", "parent", "checkpoint", "input", "plan"]})


def emit(root, name, frame, columns=None):
    frame.to_csv(root / (name + ".csv"), index=False)
    show = frame.copy()
    if columns is not None:
        show = show[[k for k in columns if k in show]]
    for m in METRICS:
        if m in show:
            if m + "_sd" in frame:
                show[m] = [f"{v:.6f} ± {s:.6f}" if pd.notna(s) else f"{v:.6f}"
                           for v, s in zip(frame[m], frame[m + "_sd"])]
            else:
                show[m] = [f"{v:.6f}" if pd.notna(v) else "NA" for v in show[m]]
    if "domain" in show:
        show["domain"] = show.domain.replace({"SWAT": "SWaT"})
    note = ("Metrics use raw [0,1] units. SD, where present, is the sample SD across the declared "
            "training/adaptation seeds, never across SMD devices. A blank SD denotes one result. "
            "SMD first averages all 28 devices inside each seed. The shared endpoint axis does not "
            "make context, training rights, model size or release time identical.\n\n")
    (root / (name + ".md")).write_text(note + show.fillna("NA").to_markdown(index=False) + "\n", encoding="utf-8")
    (root / (name + ".tex")).write_text("% " + note.replace("\n", " ").rstrip() + "\n" +
        show.to_latex(index=False, escape=True, na_rep="NA").replace("±", r"\(\pm\)"), encoding="utf-8")


def aggregate_external(entity):
    if not len(entity):
        return pd.DataFrame()
    t = entity.copy()
    t["domain"] = t.task.where(~t.task.str.startswith("machine-"), "SMD")
    rows = []
    keys = ["domain", "method", "mode", "panel"]
    for vals, g in t.groupby(keys, dropna=False):
        expected = 28 if vals[0] == "SMD" else 1
        per_seed = []
        for seed, u in g.groupby("seed", dropna=False):
            if u.task.nunique() != expected:
                continue
            per_seed.append(dict(seed=seed, **{m: u[m].mean() for m in METRICS}))
        if not per_seed:
            continue
        v = pd.DataFrame(per_seed)
        deterministic = v.seed.isna().all()
        row = dict(zip(keys, vals), model=vals[1], entities=expected,
                   training_seeds=0 if deterministic else len(v), runs=len(v),
                   complete_seeds="deterministic" if deterministic else ",".join(str(int(s)) for s in v.seed),
                   training=g.permission.iloc[0], availability=g.timing.iloc[0],
                   context=g.context.iloc[0], axis=g.axis.iloc[0],
                   seed_scope=g.seed_scope.iloc[0])
        for m in METRICS:
            row[m] = v[m].mean()
            row[m + "_sd"] = v[m].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def build(published, output, supplement=None, baseline=None):
    published, output = Path(published), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = read(published / "summary.csv")
    current = raw[raw.cohort.eq("all_available") & raw.arm.isin(["base", "full"])].copy()
    current["model"] = current.arm.map({"base": "Complete MMA (project protocol)",
        "full": "Lag-aligned fractional masked"})
    current["availability"] = "At endpoint t after all W192 observations; five fixed complementary mask pairs"
    current["context"] = "W192/P16; d64/3 layers; common_channel; no current-window instance norm"
    current["axis"] = current.panel.map({"public": "Frozen public endpoint axis", "query": "Frozen isolated QUERY endpoint axis"})
    current["seed_scope"] = "Three matched network seeds 2025/2026/2027"
    current["runs"] = current.training_seeds
    refs = read(published / "reference_summary.csv")
    refs["panel"] = "public"
    refs["axis"] = "Frozen public endpoint axis; original bank coverage checked"
    refs["context"] = refs.arm.map({"official": "W100; official pretrained", "TimeRCD": "W5000; official pretrained",
        "DADA": "W100; official pretrained", "LEFT": "W192; target-specific author architecture",
        "CATCH": "PSM author seq/patch192/8", "PCA": "Pointwise normal FIT PCA residual"}).fillna("See archived method metadata")
    refs["seed_scope"] = np.where(refs.training_seeds.eq(1), "One retained trained/pretrained result",
        "Three archived CATCH training seeds 0/1/2; not paired with candidate seeds")
    refs["complete_seeds"] = np.where(refs.arm.eq("CATCH"), "0,1,2", "archived")
    refs["runs"] = refs.training_seeds
    upstream = refs.arm.isin(["official", "TimeRCD", "DADA"])
    refs.loc[upstream, "training_seeds"] = np.nan
    refs.loc[upstream, "complete_seeds"] = "upstream seed not recorded in this bank"
    refs.loc[upstream, "seed_scope"] = "One official checkpoint; upstream training seed unspecified, no seed SD"
    refs.loc[refs.arm.eq("PCA"), "training_seeds"] = 0
    refs.loc[refs.arm.eq("PCA"), "complete_seeds"] = "deterministic"
    refs.loc[refs.arm.eq("PCA"), "seed_scope"] = "One deterministic normal FIT; no stochastic training seed"
    refs["mode"] = np.where(refs.arm.isin(["LEFT", "CATCH", "PCA"]), "Target-normal training", "Frozen pretrained")
    normal = pd.concat([current[current.panel.eq("public") & current.stage.isin(["N", "scratch_N"])],
        refs[refs.arm.isin(["LEFT", "CATCH", "PCA"])]], ignore_index=True)
    frozen = pd.concat([current[current.panel.eq("public") & current.stage.eq("Z")],
        refs[refs.arm.isin(["official", "TimeRCD", "DADA"])]], ignore_index=True)
    mixed = current[current.panel.eq("query") & current.stage.isin(["Z", "U", "S"])].copy()
    extras = []
    if supplement and Path(supplement).exists():
        extras.append(read(supplement))
    if baseline and Path(baseline).exists():
        t = read(baseline)
        axis = read(published / "entity.csv")[["task", "panel", "start", "stop", "positives"]].drop_duplicates()
        check = t.merge(axis, on=["task", "panel"], suffixes=("", "_expected"), validate="many_to_one")
        assert len(check) == len(t), "Unknown baseline target/panel"
        mismatch = (check.start != check.start_expected) | (check.stop != check.stop_expected)
        if mismatch.any():
            partial=check[mismatch]
            assert partial.method.eq("CATCH").all() and partial.status.eq("partial_axis_native_tail").all()
            plan=read(output/"catch_common"/"planned_catch_axes.csv")
            witness=partial.merge(plan,on=["task","panel"],validate="many_to_one")
            assert len(witness)==len(partial)
            assert (witness.start==witness.common_start).all() and (witness.stop==witness.common_stop).all()
            assert (witness.start_expected==witness.original_start).all() and (witness.stop_expected==witness.original_stop).all()
            partial.to_csv(output/"original_axis_exclusions.csv",index=False)
            # These rows belong only in the all-method common-axis supplement.
            # Never mix their metrics with the original-axis ranking.
            t=t.loc[~mismatch.to_numpy()].copy();check=check.loc[~mismatch].copy()
        for key in ["start", "stop", "positives"]:
            assert np.array_equal(check[key], check[key+"_expected"]), ("Baseline axis mismatch", key)
        t["mode"] = "Target-normal training"
        t["axis"] = "Frozen public / isolated QUERY endpoints; exact slice and label denominator checked"
        t["seed_scope"] = np.where(t.seed.isna(), "One deterministic normal FIT; no stochastic training seed", "Registered single training seed2025")
        extras.append(t)
    if extras:
        extra = aggregate_external(pd.concat(extras, ignore_index=True))
        mixed = pd.concat([mixed, extra[extra.panel.eq("query") &
            (extra["mode"].eq("Z") | extra["mode"].str.startswith("U"))]], ignore_index=True)
        normal = pd.concat([normal, extra[extra.panel.eq("public")]], ignore_index=True)
        emit(output, "archived_event_reference", extra[extra["mode"].eq("F")],
             ["domain", "model", "mode", "training", "entities", "training_seeds", *METRICS])
        emit(output, "normal_query_reference", extra[extra.panel.eq("query") & extra["mode"].eq("Target-normal training")],
             ["domain", "model", "mode", "training", "entities", "training_seeds", *METRICS])
    columns = ["domain", "model", "mode", "training", "entities", "runs", "training_seeds", *METRICS]
    for name, t in [("public_normal", normal), ("public_frozen", frozen), ("mixed_query", mixed)]:
        t = t.sort_values(["domain", "model", "mode"]).reset_index(drop=True)
        emit(output, name, t, columns)
        emit(output, name + "_permissions", t[[k for k in ["domain", "model", "mode", "panel", "training",
            "entities", "training_seeds", "complete_seeds", "seed_scope", "context", "availability", "axis"] if k in t]])
    provenance = {str(published / n): sha(published / n) for n in ["summary.csv", "reference_summary.csv", "references.csv"]}
    if supplement and Path(supplement).exists():
        provenance[str(supplement)] = sha(supplement)
    if baseline and Path(baseline).exists():
        provenance[str(baseline)] = sha(baseline)
    if (published / "entity.csv").exists():
        entity = read(published / "entity.csv")
        cols = ["task", "panel", "start", "stop", "positives"]
        axis = entity[cols].drop_duplicates().sort_values(["panel", "task"])
        assert not axis.duplicated(["task", "panel"]).any()
        axis["points"] = axis.stop-axis.start
        axis.to_csv(output / "axis_registry.csv", index=False)
    (output / "table_inputs.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


def evaluate_bank(path, task, mode, method, panel, seed, permission, context, timing,
                  expected_sha=None, seed_scope="One retained source/network seed2025", index_origin=0):
    from .data import Target
    from ..native_fraction.measure import labels, volumes
    from ..left_smd_reliability_eval import independent_check
    from sklearn.metrics import average_precision_score, roc_auc_score
    path = Path(path)
    digest = sha(path)
    if expected_sha:
        assert digest == expected_sha, (path, digest, expected_sha)
    a, b = Target(task).panels[panel]
    with np.load(path) as bank:
        index = bank["index"] + index_origin
        keep = (index >= a) & (index < b)
        idx = index[keep]
        assert np.array_equal(idx, np.arange(a, b)), (task, path, a, b, idx.min(), idx.max())
        score = bank["score"][keep]
        key = "available_index" if "available_index" in bank else "available"
        available = bank[key][keep] + index_origin
        assert np.all(available >= idx)
        assert np.isfinite(score).all()
    y = labels(task)[a:b]
    ap, roc = average_precision_score(y, score), roc_auc_score(y, score)
    error = float(np.max(np.abs(np.array(independent_check(y, score)) - [ap, roc])))
    assert error < 1e-10
    pr, vr = volumes(y, score)
    return dict(task=task, method=method, mode=mode, panel=panel, seed=seed,
        start=a, stop=b, points=b-a, positives=int(y.sum()), AP=ap, ROC_AUC=roc,
        VUS_PR=pr, VUS_ROC=vr, bank_sha256=digest, bank_path=str(path), permission=permission,
        context=context, timing=timing, seed_scope=seed_scope, axis="Frozen isolated QUERY endpoint axis",
        AP_ROC_check=error, release_delay_min=int((available-idx).min()),
        release_delay_max=int((available-idx).max()))


def reuse(output):
    """CPU-only reevaluation of the predeclared retained native/LEFT banks."""
    output = Path(output);output.mkdir(parents=True, exist_ok=True)
    from .data import tasks, Target
    start = time.perf_counter()
    rows, witnesses = [], []
    dev = Path("results/unified_lag_dev_v1")
    manifest = read(dev / "bank_manifest.csv")
    for task in ["PSM", "SWAT"]:
        for mode in ["Z", "U", "F"]:
            row = manifest[(manifest.domain == task) & manifest.arm.eq("native") &
                manifest["mode"].eq(mode) & manifest.panel.eq("query")].iloc[0]
            item = evaluate_bank(dev / row.path, task, mode,
                "TimeRadar backbone + project native continuation", "query", 2025,
                "Official initialization + TEP/HAI normal source; " +
                    ("mixed target CopyMSE + equal normal source replay; decoder-only U2000" if mode == "U" else
                     "one event + normal support; project native F" if mode == "F" else "frozen shared source decoder"),
                "W100 TimeRadar; B1/norm0; ten copies; terminal variance; shared TEP/HAI source240",
                "Causal endpoint t; retained 612-point role eligibility", expected_sha=row.sha256)
            rows.append(item)
            witnesses.append(dict(task=task, method=item["method"], mode=mode,
                source_manifest=str(dev / "bank_manifest.csv"), expected_bank=row.sha256,
                same_query_axis=True, new_training=False, new_forward=False))
    smdroot = Path("results/timeradar_history_smd28_v1")
    manifest = read(smdroot / "bank_manifest.csv")
    for task in [x for x in tasks() if x.startswith("machine-")]:
        for mode in ["Z", "U"]:
            row = manifest[manifest.entity.eq(task) & manifest.stage.eq(mode) & manifest.arm.eq("native")].iloc[0]
            item = evaluate_bank(smdroot / task / "scores" / f"{mode}_native.npz", task, mode,
                "TimeRadar backbone + project native continuation", "query", 2025,
                "Official initialization + TEP/HAI normal source; " +
                    ("mixed target CopyMSE + equal normal source replay; decoder-only U2000" if mode == "U" else "frozen shared source decoder"),
                "W100 TimeRadar; B1/norm0; ten copies; terminal variance; shared TEP/HAI source240",
                "Causal endpoint t; retained 612-point role eligibility", expected_sha=row.bank_sha256)
            rows.append(item)
            witnesses.append(dict(task=task, method=item["method"], mode=mode,
                source_manifest=str(smdroot / "bank_manifest.csv"), expected_bank=row.bank_sha256,
                same_query_axis=True, new_training=False, new_forward=False))
    # LEFT source is each target's normal training prefix, not the shared TEP/HAI pool.
    # The archive contains different widths/training budgets and retrospective W192 release.
    for task in ["PSM", "SWAT"]:
        for seed in [2025, 2026, 2027]:
            if task == "PSM":
                folder = Path("results/left_author_psm_source_replay_20261118_v1") / f"seed{seed}" / "R"
            elif seed == 2025:
                folder = Path("results/left_author_swat_source_replay_20261118_v1/R")
            else:
                folder = Path("results/left_author_swat_source_replay_repeats_20261118_v1") / f"seed{seed}" / "R"
            receipt = json.loads((folder / "RECEIPT.json").read_text())
            bank = [x for x in receipt["banks"] if x["role"] == "QUERY"][0]
            rows.append(evaluate_bank(folder / bank["relative"], task, "U: project ordinary source replay",
                "LEFT + project mixed-target replay (archived)", "query", seed,
                "Target-normal author-trained initialization; mixed target + same-target normal replay; all parameters U2000",
                "W192/stride192 native LEFT; d128/e1/h8 (MMA d64/e3); target-normal scaler includes SELECT",
                "Retrospective position score released at containing window end; delay0..191",
                expected_sha=bank["sha256"], seed_scope="Three adaptation seeds; one target-normal source checkpoint"))
            witnesses.append(dict(task=task, method=rows[-1]["method"], seed=seed, source_receipt=str(folder / "RECEIPT.json"),
                expected_bank=bank["sha256"], same_query_axis=True, strict_shared_source_match=False,
                new_training=False, new_forward=False))
    pd.DataFrame(rows).to_csv(output / "supplemental_entity.csv", index=False)
    (output / "reuse_witnesses.json").write_text(json.dumps(dict(rows=witnesses, seconds=time.perf_counter()-start,
        no_training=True, no_forward=True, query_labels_evaluation_only=True), indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser();sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build");b.add_argument("--published", type=Path, required=True);b.add_argument("--output", type=Path, required=True);b.add_argument("--supplement", type=Path);b.add_argument("--baseline", type=Path)
    r = sub.add_parser("reuse");r.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "build":build(a.published, a.output, a.supplement, a.baseline)
    else:reuse(a.output)


if __name__ == "__main__":main()
