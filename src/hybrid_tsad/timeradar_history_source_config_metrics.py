"""Evaluate explicit checkpoint bindings and describe the fixed SMD score ranges."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median, stdev
import time

import numpy as np
from sklearn.metrics import average_precision_score

from .left_decoder_context_metrics import AUTHOR
from .left_smd_reliability_eval import ranked
from .native_v_conditioning import sha
from .timeradar_history_paper import SMD, read
from .timeradar_history_paper_metrics import shard_bank, truth
from .timeradar_history_smd import METRICS, array_hash
from .timeradar_history_source_budget_metrics import csv_rows, old_row
from .timeradar_history_source_config import ARCHIVE, bank_root, binding
from .trajectory_evaluation import load_author_metric, save_rows
from .trajectory_experiment import dump


PANELS = ("public_common", "isolated_Z")
KEY = ("source_fold", "source_budget", "dataset", "task", "panel")
MATCH = {"native_240": (240, "native"), "history_240": (240, "history"),
         "native_1920": (1920, "native"), "history_1920": (1920, "history")}


def archived(workspace, lock):
    path = workspace / ARCHIVE / "entity.csv"
    assert sha(path) == lock["archived_entity_sha256"]
    tasks = {"tep_smd": tuple(lock["targets"]),
             "tep_hai": tuple(read(workspace / SMD / "contract.json")["entities"])}
    assert len(tasks["tep_hai"]) == 28
    raw = csv_rows(path)
    rows = []
    for fold, names in tasks.items():
        for task in names:
            found = [r for r in raw if r["task"] == task and r["method"] in MATCH]
            assert {(r["panel"], r["method"]) for r in found} == {
                (p, a) for p in (*PANELS, "public_endpoint") for a in MATCH}
            assert len(found) == 12
            for r in found:
                budget, arm = MATCH[r["method"]]
                bind = binding(lock, fold, budget, arm)
                rows.append(dict(old_row(r, r["dataset"], task, r["panel"]), **bind,
                                 archive_metrics_path=ARCHIVE.joinpath("entity.csv").as_posix()))
    return rows


def evaluate_bank(args):
    workspace, out, task, fold, budget, arm, lock = args
    root = bank_root(out, fold, budget)
    bind = binding(lock, fold, budget, arm)
    target = lock["targets"][task]
    idx, scores, digest = shard_bank(root, task, arm, "public")
    np.testing.assert_array_equal(idx, np.arange(*target["public_axis"]))
    shards = []
    for part in range(target["parts"]):
        path = root / "scores/public" / task / arm / f"{part}.npz"
        receipt = read(path.with_suffix(".json"))
        for field in ("source_fold", "source_budget", "source_selected_step", "source_plan_sha256",
                      "checkpoint_sha256"):
            assert receipt[field] == bind[field]
        assert receipt["target_task"] == task and receipt["evaluation_panel"] == "public_endpoint"
        assert receipt["numeric_input_sha256"] == target["public_input_sha256"]
        assert receipt["points"] == receipt["forwarded_points"] and receipt["reused_points"] == 0
        with np.load(path, allow_pickle=False) as data:
            footprint_hash = array_hash(np.column_stack(
                (data["history_start"], data["current_start"], data["available"] + 1)))
        shards.append(dict(path=path.relative_to(out).as_posix(), arm=arm,
                           footprint_sha256=footprint_hash, **receipt))
    scorer = load_author_metric(workspace / AUTHOR)
    labels = truth(workspace, task)
    rows = []
    for panel, axis in (("public_common", target["public_axis"]),
                        ("isolated_Z", target["query_axis"])):
        a, b = axis
        selected = (idx >= a) & (idx < b)
        np.testing.assert_array_equal(idx[selected], np.arange(a, b))
        y = labels[idx[selected]]
        metrics, error = ranked(y, scores[selected], scorer)
        rows.append(dict(dataset=task, task=task, panel=panel, **bind, seed=2025,
            timing="Causal at W100 endpoint with 512-point pre-window footprint",
            permission="Fixed normal TEP + HAI source weights; unchanged target normal scaler",
            start=a, stop=b, points=b-a, positives=int(y.sum()), bank_sha256=digest,
            numeric_input_sha256=target["public_input_sha256" if panel == "public_common"
                                          else "query_input_sha256"],
            origin="new_public_forward" if panel == "public_common" else "verified_public_slice",
            independent_AP_ROC_error=error, **metrics))
    print("EVALUATED", task, fold, budget, arm, flush=True)
    return rows, shards


def group(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    return groups


def differences(rows):
    pairs = []
    for key, cells in group(rows, KEY).items():
        by = {r["arm"]: r for r in cells}
        assert len(cells) == 2 and set(by) == {"native", "history"}
        h, n = by["history"], by["native"]
        assert all(h[k] == n[k] for k in ("start", "stop", "points", "positives", "seed"))
        pairs.append(dict(zip(KEY, key), start=h["start"], stop=h["stop"], points=h["points"],
            positives=h["positives"], native_selected_step=n["source_selected_step"],
            history_selected_step=h["source_selected_step"],
            **{k: h[k] - n[k] if h[k] is not None and n[k] is not None else None for k in METRICS}))
    return pairs


def summarize(rows, paired):
    keys = ("source_fold", "source_budget", "dataset", "panel")
    summary = []
    for arm, values in (("native", [r for r in rows if r["arm"] == "native"]),
                        ("history", [r for r in rows if r["arm"] == "history"]),
                        ("history_minus_native", paired)):
        for key, cells in group(values, keys).items():
            row = dict(zip(keys, key), arm=arm, entities=len(cells),
                       points=sum(r["points"] for r in cells), positives=sum(r["positives"] for r in cells))
            assert row["entities"] == (28 if row["dataset"] == "SMD" else 1)
            for metric in METRICS:
                x = [r[metric] for r in cells if r[metric] is not None]
                row.update({metric: mean(x) if x else None, f"{metric}_n": len(x),
                            f"{metric}_device_sd": stdev(x) if len(x) > 1 else None,
                            f"{metric}_median": median(x) if x else None})
                if arm == "history_minus_native":
                    row.update({f"{metric}_wins": sum(v > 0 for v in x),
                                f"{metric}_ties": sum(v == 0 for v in x),
                                f"{metric}_losses": sum(v < 0 for v in x)})
            summary.append(row)
    return summary


def smd_diagnostics(workspace, out, lock, rows):
    reports = []
    for task in sorted({r["task"] for r in rows if r["dataset"] == "SMD"}):
        by = {(r["panel"], r["source_budget"], r["arm"]): r for r in rows if r["task"] == task}
        h = by["public_endpoint", 1920, "history"]
        q = by["isolated_Z", 1920, "history"]
        full_axis = np.arange(h["start"], h["stop"])
        query = (full_axis >= q["start"]) & (full_axis < q["stop"])
        np.testing.assert_array_equal(full_axis[query], np.arange(q["start"], q["stop"]))
        assert 0 < query.sum() < len(full_axis)
        label = truth(workspace, task)[full_axis]
        assert label.sum() == h["positives"] and label[query].sum() == q["positives"]
        scores = {}
        for arm in ("native", "history"):
            bind = binding(lock, "tep_hai", 1920, arm)
            root = workspace / ARCHIVE / "scores/public" / task / arm
            parts = [read(p) for p in root.glob("*.json")]
            assert parts and all(r["checkpoint_sha256"] == bind["checkpoint_sha256"] for r in parts)
            axis, bank, digest = shard_bank(workspace / ARCHIVE, task, arm, "public")
            np.testing.assert_array_equal(full_axis, axis)
            assert digest == by["public_endpoint", 1920, arm]["bank_sha256"]
            scores[arm] = bank
        for name, mask in (("public_endpoint", np.ones(len(full_axis), dtype=bool)),
                           ("isolated_Z", query), ("public_outside_query", ~query)):
            axis, y = full_axis[mask], label[mask]
            ap = {arm: average_precision_score(y, bank[mask]) if y.any() else None
                  for arm, bank in scores.items()}
            if name != "public_outside_query":
                for arm in scores:
                    archived_ap = by[name, 1920, arm]["AP"]
                    if archived_ap is not None:
                        assert abs(ap[arm] - archived_ap) < 1e-12
            reports.append(dict(task=task, panel=name, start=int(axis[0]), stop=int(axis[-1])+1,
                points=len(axis), positives=int(y.sum()), contiguous=len(axis) == axis[-1]-axis[0]+1,
                native_AP=ap["native"], history_AP=ap["history"],
                history_minus_native_AP=ap["history"]-ap["native"] if y.any() else None,
                NA_reason="" if y.any() else "no positive points"))
    assert len(reports) == 84
    save_rows(out / "smd_range_entity.csv", reports)
    summary = []
    for (panel,), cells in group(reports, ("panel",)).items():
        values = [r for r in cells if r["positives"] > 0]
        x = [r["history_minus_native_AP"] for r in values]
        summary.append(dict(panel=panel, points=sum(r["points"] for r in cells),
            positives=sum(r["positives"] for r in cells), total_devices=len(cells), AP_devices=len(values),
            native_AP=mean(r["native_AP"] for r in values), history_AP=mean(r["history_AP"] for r in values),
            AP_difference=mean(x), median_difference=median(x),
            wins=sum(v > 0 for v in x), ties=sum(v == 0 for v in x), losses=sum(v < 0 for v in x)))
    save_rows(out / "smd_range_summary.csv", summary)


def diagnostics(workspace, out):
    lock = read(out / "source_config_lock.json")
    smd_diagnostics(workspace, out, lock, archived(workspace, lock))


def check_archived_pairs(workspace, out, lock):
    archive = csv_rows(workspace / ARCHIVE / "score_manifest.csv")
    for task, target in lock["targets"].items():
        for arm in ("native", "history"):
            selected = binding(lock, "tep_smd", 1920, arm)
            shards = [r for r in archive if r["task"] == task and r["method"] == arm]
            assert shards and len(shards) == target["parts"]
            assert all(r["fold"] == "tep_smd" and r["checkpoint_sha256"] == selected["checkpoint_sha256"]
                       and r["numeric_input_sha256"] == target["public_input_sha256"] for r in shards)
    assert (out / "smd_range_summary.csv").is_file()


def evaluate(workspace, out, workers):
    started = time.monotonic()
    assert read(out / "queue_status.json")["complete"]
    lock = read(out / "source_config_lock.json")
    check_archived_pairs(workspace, out, lock)
    reference = archived(workspace, lock)
    rows = [r for r in reference if r["panel"] in PANELS]
    jobs = [(workspace, out, task, lock["new_score_source_fold"], budget, arm, lock)
            for task in lock["targets"] for budget, arm in MATCH.values()]
    shards = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result, receipts in pool.map(evaluate_bank, jobs):
            rows.extend(result)
            shards.extend(receipts)
    for key, cells in group(rows, ("dataset", "task", "panel")).items():
        assert len({(r["start"], r["stop"], r["points"], r["positives"]) for r in cells}) == 1, key
    assert len(shards) == 112 and len(rows) == 256
    pairs = differences(rows)
    save_rows(out / "entity.csv", rows)
    save_rows(out / "entity_pairs.csv", pairs)
    save_rows(out / "summary.csv", summarize(rows, pairs))
    save_rows(out / "score_manifest.csv", shards)
    combos = []
    for (fold, budget, arm, task), parts in group(shards,
            ("source_fold", "source_budget", "arm", "target_task")).items():
        evaluated = [r for r in rows if (r["source_fold"], r["source_budget"], r["arm"], r["task"]) ==
                     (fold, budget, arm, task)]
        assert len(evaluated) == 2 and len({r["bank_sha256"] for r in evaluated}) == 1
        combos.append(dict(**binding(lock, fold, budget, arm), target_task=task,
            bank_sha256=evaluated[0]["bank_sha256"], public_points=sum(r["points"] for r in parts),
            public_input_sha256=lock["targets"][task]["public_input_sha256"],
            query_input_sha256=lock["targets"][task]["query_input_sha256"],
            query_points=next(r["points"] for r in evaluated if r["panel"] == "isolated_Z"),
            shards=len(parts), seconds=sum(r["seconds"] for r in parts),
            peak_bytes=max(r["peak_bytes"] for r in parts)))
    save_rows(out / "combinations.csv", combos)
    added = [r for r in rows if r["origin"] != "archived"]
    error = max(float(r["independent_AP_ROC_error"]) for r in added)
    assert error < 1e-10
    dump(out / "metric_review.json", dict(new_panels=len(added),
        verified_smd_AP_ranges=["public_endpoint", "isolated_Z"],
        new_AP_ROC_max_error=error, VUS="Existing fixed implementation; no independent VUS implementation",
        new_query_footprint_match=True, absent_scores_filled=False, query_forwarded_points=0))
    dump(out / "cost.json", dict(new_source_training_endpoints=0, new_target_adaptation_endpoints=0,
        score_GPU="NVIDIA A40", score_shards=len(shards), score_combinations=len(combos),
        forwarded_points=sum(r["forwarded_points"] for r in shards),
        score_process_seconds=sum(r["seconds"] for r in shards),
        peak_GPU_bytes=max(r["peak_bytes"] for r in shards),
        evaluate_CPU_wall_seconds=time.monotonic()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("evaluate", "diagnostics"))
    parser.add_argument("workspace", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate(args.workspace, args.out, args.workers)
    else:
        diagnostics(args.workspace, args.out)
