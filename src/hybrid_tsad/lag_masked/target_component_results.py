"""Evaluate sealed scores and rebuild the fixed two-component comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .external_comparison import sha as digest
from .retained_results import METRICS, table

ROOT = Path("results/lag_masked_target_components_v1")
DEFAULT_OUTPUT = Path("docs/experiments/lag_masked/context_repair/target_components")
PUBLIC = Path("docs/experiments/lag_masked/external_comparison")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frame(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def append_rows(dest, by_name):
    for file, rows in by_name.items():
        pd.DataFrame(rows).to_csv(dest / (file + ".csv"), index=False)


def summarize_mechanisms(records):
    # The existing banks use noise=.1 only for the sustained platform panel.
    scenarios = np.where(records.noise.eq(.1), "platform", "short_response")
    return records.assign(scenario=scenarios).groupby(
        ["setting", "arm", "bank", "scenario", "comparison", "unit"], as_index=False
    )[["AUC", "paired_mean", "paired_median", "win"]].mean()


def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2], strict=True))


def label_analysis(setting, task, lo, hi, label, score_vectors, components, sealed_metric):
    from sklearn.metrics import average_precision_score, roc_auc_score

    endpoints = np.arange(lo, hi)
    events = label[endpoints]
    prefix = np.r_[0, np.cumsum(label, dtype=np.int64)]
    clean = prefix[endpoints + 1] == prefix[endpoints - 191]
    group_masks = {"event": events, "full_normal_w192": clean,
                   "normal_endpoint_overlap": ~events & ~clean}
    event_intervals = [(a, b) for a, b in intervals(label) if a < hi and b > lo]
    normal_intervals = [(a, b) for a, b in intervals(~label) if a < hi and b > lo]
    ranks = {name: rankdata(vector, method="average") / len(vector)
             for name, vector in score_vectors.items()}
    results = {key: [] for key in ("score_distributions", "event_intervals", "normal_intervals",
                                  "rank_effects", "event_effects", "event_concentration",
                                  "score_components")}
    for name, scores in score_vectors.items():
        meta = dict(setting=setting, task=task, arm=name)
        for group, at in group_masks.items():
            if at.any():
                q05, median, q95, q99 = np.quantile(scores[at], [.05, .5, .95, .99])
                results["score_distributions"].append(dict(**meta, group=group, count=int(at.sum()),
                    mean=float(scores[at].mean()), q05=q05, median=median, q95=q95, q99=q99,
                    mean_rank=float(ranks[name][at].mean())))
        for kind, spans in (("event_intervals", event_intervals), ("normal_intervals", normal_intervals)):
            for num, (a, b) in enumerate(spans):
                ix = slice(max(a, lo) - lo, min(b, hi) - lo)
                subset = scores[ix]
                results[kind].append(dict(**meta, interval=num, start=a, stop=b,
                    query_points=len(subset), full_normal_w192=int(clean[ix].sum()),
                    score_mean=float(subset.mean()), score_median=float(np.median(subset)),
                    score_q95=float(np.quantile(subset, .95)), score_q99=float(np.quantile(subset, .99)),
                    mean_rank=float(ranks[name][ix].mean())))
    for arm, vectors in components.items():
        for key, vector in vectors.items():
            ap, roc = average_precision_score(events, vector), roc_auc_score(events, vector)
            results["score_components"].append(dict(setting=setting, task=task, arm=arm, readout=key,
                                                      AP=ap, ROC_AUC=roc, official=False))
    for arm in ("10", "01"):
        for reference in ("Z", "00", "11"):
            change = score_vectors[arm] - score_vectors[reference]
            shift = ranks[arm] - ranks[reference]
            meta = dict(setting=setting, task=task, arm=arm, reference=reference)
            for group, at in group_masks.items():
                if at.any():
                    results["rank_effects"].append(dict(**meta, group=group, count=int(at.sum()),
                        mean_score_change=change[at].mean(), median_score_change=np.median(change[at]),
                        mean_rank_change=shift[at].mean(), median_rank_change=np.median(shift[at]),
                        rank_down_fraction=(shift[at] < 0).mean()))
            winner = []
            for num, (a, b) in enumerate(event_intervals):
                ix = slice(max(a, lo) - lo, min(b, hi) - lo)
                row = dict(**meta, event=num, start=a, stop=b,
                           points=ix.stop-ix.start, mean_rank_change=shift[ix].mean(),
                           median_rank_change=np.median(shift[ix]),
                           mean_score_change=change[ix].mean(), rank_down_fraction=(shift[ix] < 0).mean())
                winner.append(row)
                results["event_effects"].append(row)
            effects = np.asarray([r["mean_rank_change"] for r in winner])
            lengths = np.asarray([r["points"] for r in winner])
            positive = np.maximum(effects, 0.) * lengths
            results["event_concentration"].append(dict(**meta, events=len(effects),
                wins=int((effects > 0).sum()), ties=int((effects == 0).sum()), losses=int((effects < 0).sum()),
                median_event_rank_change=np.median(effects), pointweighted_rank_change=np.average(effects, weights=lengths),
                largest_positive_event_share=positive.max()/positive.sum() if positive.sum() else np.nan,
                AP_delta=sealed_metric[arm]["AP"]-sealed_metric[reference]["AP"]))
    return results


def collect(axis_file):
    from .context_repair_run import ROOT as ARCHIVE, bank_path, weights
    from .target_components import ARMS, SETTINGS, STEPS, checkpoint

    start = time.perf_counter()
    axes = frame(axis_file).set_index(["task", "panel"])
    queue = ROOT / "queue"
    archive_preflight = read(ROOT / "preflight.json")
    registry, mechanism_frames = {}, []
    normal_rows, param_rows, adam_rows, jobs = [], [], [], []
    # The existence check precedes any import of target evaluation utilities.
    for setting, arm in ARMS:
        name = setting + "_" + arm
        final = checkpoint(setting, arm, 2000)
        endpoint = read(final.parent / "done.json")
        assert endpoint["steps"] == 2000 and endpoint["seed"] == 2025 and not endpoint["target_labels_read"]
        assert all(digest(checkpoint(setting, arm, step)) == endpoint["checkpoints"][str(step)]
                   for step in STEPS)
        assert endpoint["final_sha"] == endpoint["checkpoints"]["2000"]
        assert endpoint["checkpoints"]["0"] == archive_preflight["settings"][setting]["endpoint_initial"][arm]
        score_file = ROOT / "score" / name / "receipt.json"
        score = read(score_file)
        assert score["parent"] == endpoint["final_sha"]
        assert score["window"] == 192 and score["mask_pairs"] == 5 and score["seed"] == 2025
        assert score["calibration"] == digest(ARCHIVE / "calibration.json")
        assert score["replayed_exact_formula_max_error"] <= 2e-6
        assert digest(score_file.parent / "scores.npz") == score["bank"]
        assert digest(score_file.parent / "diagnostic_scores.npz") == score["diagnostic_bank"]
        mechanism = read(ROOT / "mechanism" / name / "receipt.json")
        assert mechanism["checkpoint"] == endpoint["final_sha"] and mechanism["rows"] == 120
        mp = ROOT / "mechanisms" / name
        assert digest(mp / "scores.npz") == mechanism["scores"]
        mf = frame(mp / "metrics.csv")
        mechanism_frames.append(mf.assign(setting=setting, arm=arm, weight=endpoint["final_sha"]))
        diagnostic_folder = ROOT / "diagnose" / name
        diagnostic = read(diagnostic_folder / "receipt.json")
        assert not diagnostic["target_labels_read"]
        assert digest(diagnostic_folder / "normal_function_probe.npz") == diagnostic["function_bank"]
        normal_rows.extend(diagnostic["normal"])
        param_rows.extend(diagnostic["parameters"])
        adam_rows.extend(diagnostic["adam_counterfactual"])
        for prefix in ("", "score_", "mechanism_", "diagnose_"):
            job = read(queue / (prefix + name + ".run.json"))
            assert job["returncode"] == 0 and job["produced"]
            jobs.append(job)
        registry[name] = dict(checkpoints=endpoint, score=score, mechanism=mechanism,
                              normal_function_bank=diagnostic["function_bank"])
    from ..native_fraction.measure import labels
    from ..native_fraction.revision_metrics import measure

    score_paths = [ROOT / "score" / (setting + "_" + arm) / "receipt.json" for setting, arm in ARMS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(measure, score_paths))

    entity, paired, factorial = [], [], []
    analysis = {}
    archive_identities = {}
    for setting, (task, mode, reference) in SETTINGS.items():
        lo, hi, positives, count = map(int, axes.loc[(task, "query")])
        checkpoint_refs = {"Z": "raw", "00": "raw_S", "11": reference}
        paths = {key: bank_path(name, task) for key, name in checkpoint_refs.items()}
        paths.update({arm: ROOT / "score" / (setting + "_" + arm) for arm in ("10", "01")})
        label = labels(task) > 0
        assert int(label[lo:hi].sum()) == positives and hi-lo == count
        cells, vectors, components = {}, {}, {}
        input_refs = []
        for arm, dst in paths.items():
            receipt = read(dst / "receipt.json")
            assert receipt["input"]["panels"]["query"] == [lo, hi]
            assert receipt["seed"] == 2025 and digest(dst / "scores.npz") == receipt["bank"]
            input_refs.append(tuple(receipt["input"][key] for key in ("numeric", "plan", "origin")))
            if arm in checkpoint_refs:
                name = checkpoint_refs[arm]
                assert receipt["parent"] == digest(weights(name))
                mp = ARCHIVE / "mechanisms" / name
                mr = read(mp / "receipt.json")
                assert mr["checkpoint"] == receipt["parent"] and mr["rows"] == 120
                assert digest(mp / "scores.npz") == mr["scores"]
                mechanism_frames.append(frame(mp / "metrics.csv").assign(
                    setting=setting, arm=arm, weight=receipt["parent"]))
                archive_identities[setting + "_" + arm] = dict(score=receipt, mechanism=mr)
            with np.load(dst / "scores.npz") as z:
                vectors[arm] = z[receipt["name"] + "_query"]
            if arm in ("10", "01"):
                with np.load(dst / "diagnostic_scores.npz") as z:
                    components[arm] = {key: z[key] for key in ("absolute", "cosine", "base")}
            result = frame(dst / "metrics.csv").query("panel == 'query'").iloc[0]
            assert (result.start, result.stop, result.positives) == (lo, hi, positives)
            assert result.bank == receipt["bank"] and result.parent == receipt["parent"]
            cells[arm] = {key: float(result[key]) for key in METRICS}
            permission = ("source normal" if arm in ("Z", "00") else
                          "known target normal FIT + normal source replay" if mode == "N" else
                          "mixed unlabeled target FIT + normal source replay")
            entity.append(dict(setting=setting, task=task, axis="QUERY", seed=2025, arm=arm,
                               permission=permission, start=lo, stop=hi, points=count,
                               positives=positives, **cells[arm]))
        assert len(set(input_refs)) == 1, input_refs
        for arm in ("10", "01"):
            for reference in ("Z", "00", "11"):
                paired.append(dict(setting=setting, task=task, left=arm, right=reference,
                                   **{m: cells[arm][m]-cells[reference][m] for m in METRICS}))
        for effect, plus, minus in (("rec | patch off", ["10"], ["00"]),
                                    ("rec | patch on", ["11"], ["01"]),
                                    ("patch | rec off", ["01"], ["00"]),
                                    ("patch | rec on", ["11"], ["10"]),
                                    ("rec × patch", ["11", "00"], ["10", "01"])):
            factorial.append(dict(setting=setting, task=task, effect=effect,
                **{m: sum(cells[k][m] for k in plus)-sum(cells[k][m] for k in minus) for m in METRICS}))
        rows = label_analysis(setting, task, lo, hi, label, vectors, components, cells)
        for key, items in rows.items():
            analysis.setdefault(key, []).extend(items)
    dest = ROOT / "published"
    dest.mkdir(exist_ok=True)
    append_rows(dest, dict(query=entity, paired=paired, factorial=factorial, normal_panels=normal_rows,
                           parameter_displacements=param_rows, adam_counterfactual=adam_rows, **analysis))
    mf = pd.concat(mechanism_frames, ignore_index=True)
    mf.to_csv(dest / "mechanism_strata.csv", index=False)
    summarize_mechanisms(mf).to_csv(dest / "mechanism_summary.csv", index=False)
    pd.DataFrame(jobs).drop(columns="pid").to_csv(dest / "jobs.csv", index=False)
    from .data import write
    write(dest / "identity.json", dict(preflight=archive_preflight, endpoints=registry,
                                      old_controls=archive_identities, axis_sha=digest(axis_file),
                                      collection_seconds=time.perf_counter() - start,
                                      training_seed=2025, no_new_public_z=True, scorer_reads_labels=False))


def wait_for_seal():
    from .target_components import ARMS

    queue = ROOT / "queue"
    names = [prefix + setting + "_" + arm for setting, arm in ARMS
             for prefix in ("", "score_", "mechanism_", "diagnose_")]
    def completed(name):
        receipt = queue / (name + ".run.json")
        if not receipt.is_file():
            return False
        data = read(receipt)
        return data["returncode"] == 0 and data["produced"]

    while not all(completed(name) for name in names):
        failures = [path.name for path in queue.glob("*.failed.json")]
        if failures:
            raise RuntimeError(f"Resolve failed jobs before evaluation: {failures}")
        time.sleep(15)


def publish(source, output):
    """Rebuild the compact paper-facing Markdown and LaTeX from full precision."""
    output.mkdir(parents=True, exist_ok=True)
    for name in ("query", "paired", "factorial"):
        data = frame(source / (name + ".csv"), dtype={"arm": str, "left": str, "right": str})
        if name == "factorial":
            data["effect"] = data.effect.str.replace(" | ", " given ", regex=False)
        table(output, name, data)
    strata = frame(source / "mechanism_strata.csv", dtype={"arm": str})
    averages = summarize_mechanisms(strata).groupby(
        ["setting", "arm", "scenario", "comparison", "unit"], as_index=False
    )[["AUC", "paired_mean", "paired_median", "win"]].mean()
    table(output, "mechanism_summary", averages)
    normal = frame(source/"normal_panels.csv", dtype={"endpoint": str})
    table(output, "normal_select", normal[normal.panel.str.contains("known_normal_select") &
                                           normal.step.eq(2000)].drop(columns="sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    coll = sub.add_parser("collect")
    coll.add_argument("--axes", type=Path, default=PUBLIC / "axis_registry.csv")
    coll.add_argument("--wait", action="store_true")
    pub = sub.add_parser("publish")
    pub.add_argument("--source", type=Path, default=DEFAULT_OUTPUT / "sealed")
    pub.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "tables")
    args = parser.parse_args()
    if args.action == "collect":
        if args.wait:
            wait_for_seal()
        collect(args.axes)
    else:
        publish(args.source, args.output)
