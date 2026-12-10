"""Evaluate sealed A/C repeats and the within-group mean control on fixed axes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .external_comparison import sha
from .range_confirmation_results import DOCS as PRIOR_DOCS
from .range_confirmation_results import distributions, frame
from .range_restoration_results import score_metrics, train_rights
from .retained_results import METRICS, table
from .target_component_results import read

DOCS = PRIOR_DOCS.parent / "u_repeats"
CONTROL = "group_mean"
SEEDS = (2025, 2026, 2027)
PAIR_KEYS = ["domain", "task", "seed"]
VIS_KEYS = ["bank", "lag", "noise", "edit"]
NEW_BANKS = 330


def visibility_summary(path):
    data = frame(path)
    keys = VIS_KEYS + ["record", "mask"]
    assert not data.duplicated(keys).any()
    assert data.groupby(VIS_KEYS).size().eq(96 * 5).all()
    assert (data.sender_at_endpoint_lag_visible <= data.candidate_legal).all()
    assert data.visible_samples.between(0, 16).all()
    assert data.loc[~data.candidate_legal, ["attention_mass", "effective_value_mass"]].eq(0).all().all()
    assert (data.candidate_legal == data.visible_samples.gt(0)).all()
    assert (data.candidate_legal == data.group_size.gt(0)).all()
    data["direct_on_legal"] = data.attention_mass.where(data.candidate_legal)
    data["group_on_legal"] = data.group_attention_mass.where(data.candidate_legal)
    data["effective_on_legal"] = data.effective_value_mass.where(data.candidate_legal)
    data["top_on_legal"] = data.top_in_any_band.where(data.candidate_legal)
    groups = data.groupby(VIS_KEYS, as_index=False)
    stats = groups.agg(mask_record_count=("record", "size"),
        endpoint_sample_visible=("sender_at_endpoint_lag_visible", "mean"),
        candidate_legal=("candidate_legal", "mean"),
        visible_points_mean=("visible_samples", "mean"),
        top_in_any_band_given_legal=("top_on_legal", "mean"),
        direct_given_legal=("direct_on_legal", "mean"),
        group_mass_given_legal=("group_on_legal", "mean"),
        effective_given_legal=("effective_on_legal", "mean"))
    return stats


def collect(wait):
    from .data import write
    from .range_confirmation import ROOT as PRIOR_ROOT
    from .range_u_repeat import ROOT, RepeatRun, job_name, jobs

    started = time.perf_counter()
    queue = ROOT / "queue"
    raw = tuple(jobs())
    assert len(raw) == 127 + NEW_BANKS + 6
    if wait:
        while not all(output.is_file() and (queue / (job_name(job) + ".run.json")).is_file()
                      for job, output, _ in raw):
            failures = sorted(p.name for p in queue.glob("*.failed.json"))
            if failures:
                raise RuntimeError(f"Fixed jobs require recovery before evaluation: {failures}")
            time.sleep(30)
    preflight = read(ROOT / "preflight.json")
    prior_dir = PRIOR_ROOT / "published"
    previous = frame(prior_dir / "entity.csv")
    prior_mechanism = frame(prior_dir / "mechanism.csv")
    score_paths, timings, identity, mechanisms, availability = [], [], {}, [], []
    hash_path = cache(sha)
    for (kind, seed, arm, mode, task), out, _ in raw:
        name = job_name((kind, seed, arm, mode, task))
        receipt = read(queue / (name + ".run.json"))
        assert receipt["returncode"] == 0 and receipt["produced"]
        timings.append({k: v for k, v in receipt.items() if k != "pid"})
        meta = read(out)
        run = RepeatRun(seed)
        anchor = preflight["anchors"][str(seed)]
        checkpoint = run.checkpoint(arm, "Z" if mode == "source" else mode, task)
        assert meta["seed"] == seed
        if kind == "fit" and mode == "source":
            assert meta["arm"] == CONTROL and meta["steps"] == 4000 and meta["selected"] in range(0, 4001, 200)
            assert meta["selected_sha"] == hash_path(checkpoint) and meta["plan"] == anchor["extend_plan"]
            assert hash_path(Path(meta["parent"])) == anchor["warm"]
        elif kind == "fit":
            assert meta["arm"] == arm and meta["mode"] == mode and meta["task"] == task
            assert meta["checkpoint"] == hash_path(checkpoint) and meta["steps"] == 2000
            assert meta["parent"] == meta["reference_z"] == anchor["Z"][arm]
            assert meta["plan"] == anchor["adapt_plan"] and not meta["target_labels_read"]
            assert meta["update_rule"] == "all"
        elif kind == "score":
            assert meta["task"] == task and meta["parent"] == hash_path(checkpoint)
            assert meta["window"] == 192 and meta["mask_pairs"] == 5 and not meta["intervention"]
            assert set(meta["input"]["panels"]) == ({"public", "query"} if mode == "Z" else {"query"})
            target = preflight["targets"][task]
            assert meta["input"]["numeric"] == target["numeric"] and meta["input"]["plan"] == target["plan"]
            assert meta["input"]["panels"]["query"] == target["query"]
            score_paths.append(out.parent)
        else:
            assert meta["checkpoint"] == hash_path(checkpoint) and not meta["known_identity_used_in_deployment"]
            assert meta["scores"] == hash_path(out.with_name("scores.npz"))
            vis_file = out.with_name("visibility.csv.gz")
            assert meta["visibility_sha"] == hash_path(vis_file)
            available = visibility_summary(vis_file)
            assert available.mask_record_count.sum() == meta["visibility_rows"] == 38880
            availability.append(available.assign(seed=seed, arm=arm))
            rows = frame(out.with_name("metrics.csv")).assign(seed=seed, arm=arm)
            assert len(rows) == 120
            if arm == "C":
                old = prior_mechanism[prior_mechanism.arm.eq(arm) & prior_mechanism.seed.eq(seed)]
                keys = ["bank", "lag", "noise", "comparison", "unit"]
                match = old.merge(rows, on=keys, validate="one_to_one", suffixes=("_old", ""))
                assert len(match) == 120
                for metric in ("AUC", "paired_mean", "win"):
                    np.testing.assert_allclose(match[metric], match[metric + "_old"], atol=1e-12, rtol=0)
            else:
                mechanisms.append(rows)
        identity[name] = meta
    assert len(score_paths) == NEW_BANKS and len(mechanisms) == 3 and len(availability) == 6
    axes = previous[["axis", "task", "panel", "start", "stop", "positives"]].drop_duplicates()
    original = {(r.task, r.panel): (r.start, r.stop, r.positives)
                for r in axes[axes.axis.eq("original")].itertuples()}
    catch = {(r.task, r.panel): (r.start, r.stop)
             for r in axes[axes.axis.eq("CATCH_common")].itertuples()}
    assert len(axes) == 120 and len(original) == len(catch) == 60

    # This is the first access to the target evaluation labels in this run.
    with ProcessPoolExecutor(max_workers=8) as pool:
        observed = pool.map(score_metrics, [(p, original, catch) for p in score_paths])
        new = pd.DataFrame([row for batch in observed for row in batch])
    new["domain"] = new.task.where(~new.task.str.startswith("machine-"), "SMD")
    new["training"] = new["mode"].map(train_rights)
    assert len(new) == 840 and new.AP_ROC_check.max() < 1e-10
    entity = pd.concat([previous, new], ignore_index=True)
    assert not entity.duplicated(["seed", "task", "arm", "mode", "axis", "panel"]).any()
    # Mask availability comes from the plans; an arm cannot change that plan.
    vis = pd.concat(availability, ignore_index=True)
    folds = vis.pivot(index=["seed", *VIS_KEYS], columns="arm",
                      values=["endpoint_sample_visible", "candidate_legal", "visible_points_mean"])
    for feature in folds.columns.levels[0]:
        pd.testing.assert_series_equal(folds[feature]["C"], folds[feature][CONTROL], check_names=False)
    destination = ROOT / "published"
    destination.mkdir(exist_ok=True)
    for name, data in (("entity", new), ("mechanism", pd.concat(mechanisms, ignore_index=True)),
                       ("visibility", vis), ("timing", pd.DataFrame(timings))):
        data.to_csv(destination / f"{name}.csv", index=False)
    write(destination / "identity.json", dict(preflight=preflight, jobs=identity,
        previous_entity=sha(prior_dir / "entity.csv"), previous_mechanism=sha(prior_dir / "mechanism.csv"),
        evaluation_wall_seconds=time.perf_counter()-started))


def moments(data, by, measures=METRICS):
    group = data.groupby(list(by), as_index=False)
    average = group[list(measures)].mean()
    deviations = group[list(measures)].std(ddof=1)
    for metric in measures:
        average[f"{metric}_sd"] = deviations[metric]
    average["training_seeds"] = group.seed.nunique().seed
    return average


def effects(wide, contrasts, value_columns=METRICS):
    return pd.concat([
        pd.DataFrame({m: sum(mult * wide[m][key] for key, mult in terms)
                      for m in value_columns}).reset_index().assign(contrast=name)
        for name, terms in contrasts.items()
    ], ignore_index=True)


def publish(source, prior, output):
    output.mkdir(parents=True, exist_ok=True)
    data = pd.concat([frame(prior / "sealed" / "entity.csv"), frame(source / "entity.csv")], ignore_index=True)
    assert len(data) == 3748 and not data.duplicated(["seed", "task", "arm", "mode", "axis", "panel"]).any()
    fixed = "SMD is an equal-device macro within seed. SD is over matched network seeds. QUERY labels are post-seal only."

    def emit(name, rows, note):
        if "cohort" in rows:
            rows = rows.assign(cohort=rows.cohort.replace({"SWAT": "SWaT"}))
        table(output, name, rows, note=note + "\n\n")

    def paired(prefix, rows, note):
        domain = rows.groupby(["domain", "seed", "contrast"], as_index=False)[METRICS].mean()
        emit(prefix, moments(domain, ("domain", "contrast")), note)
        domain.to_csv(output / f"{prefix}_seed_pairs.csv", index=False)
        rows.to_csv(output / f"{prefix}_entity_seed_pairs.csv", index=False)
        entity = rows.groupby(["domain", "task", "contrast"], as_index=False)[METRICS].mean()
        entity.to_csv(output / f"{prefix}_entity_means.csv", index=False)
        dist = pd.DataFrame(distributions(entity, ["domain", "contrast"]))
        emit(f"{prefix}_device_distribution", dist,
             "Differences are averaged within device over the three matched seeds before summarizing across devices.")

    for axis in ("original", "CATCH_common"):
        panel = data[data.axis.eq(axis)]
        public = panel[panel.panel.eq("public") & panel["mode"].eq("Z") & panel.arm.isin(("C", CONTROL))]
        assert len(public) == 180
        macro = public.groupby(["domain", "arm", "seed"], as_index=False)[METRICS].mean()
        control = moments(macro[macro.arm.eq(CONTROL)], ("domain",))
        control["model"] = "Range restored, group-mean values"
        control["mode"] = "Z control"
        control["training"] = "Normal TEP+HAI source; archived target preprocessing"
        control["entities"] = np.where(control.domain.eq("SMD"), 28, 1)
        control["context"] = "W192/P16, common channel, five masks"
        control["availability"] = "Window endpoint"
        legacy = frame(prior / "tables" / f"table1_{axis}.csv")
        rows = pd.concat([legacy, control.reindex(columns=legacy.columns)], ignore_index=True)
        emit(f"table1_{axis}", rows, fixed + " External methods retain their own training permissions.")
        by_arm = public.pivot(index=PAIR_KEYS, columns="arm", values=METRICS)
        group_pairs = effects(by_arm, {"C minus group mean": [("C", 1), (CONTROL, -1)]})
        paired(f"table3_KV_{axis}", group_pairs, fixed + " Group-mean values use separately matched source training.")
        structural = frame(prior / "tables" / f"table3_structure_{axis}.csv")
        group_macro = group_pairs.groupby(["domain", "seed", "contrast"], as_index=False)[METRICS].mean()
        combined = moments(group_macro, ("domain", "contrast")).drop(columns="training_seeds")
        emit(f"table3_structure_{axis}", pd.concat([structural, combined.reindex(columns=structural.columns)],
                                                   ignore_index=True),
             fixed + " Original structural arms and within-group mean control are matched source runs.")

        target = panel[panel.panel.eq("query") & panel.arm.isin(("A", "C")) & panel["mode"].isin(("Z", "U", "S"))]
        assert len(target) == 540
        assert (target.groupby(["arm", "mode", "seed"]).task.nunique() == 30).all()
        grouped = target.groupby(["domain", "arm", "mode", "seed", "training"], as_index=False)
        macro = grouped[METRICS].mean()
        absolute = moments(macro, ("domain", "arm", "mode", "training"))
        absolute["devices"] = np.where(absolute.domain.eq("SMD"), 28, 1)
        emit(f"table2_{axis}", absolute, fixed)
        macro.to_csv(output / f"table2_{axis}_seed_absolute.csv", index=False)
        wide = target.pivot(index=PAIR_KEYS, columns=["arm", "mode"], values=METRICS)
        contrasts = {
            "C-U minus C-Z": [(("C", "U"), 1), (("C", "Z"), -1)],
            "C-U minus C-S": [(("C", "U"), 1), (("C", "S"), -1)],
            "C-U minus A-U": [(("C", "U"), 1), (("A", "U"), -1)],
            "Target data interaction: (C-U minus C-S) minus (A-U minus A-S)":
                [(("C", "U"), 1), (("C", "S"), -1), (("A", "U"), -1), (("A", "S"), 1)],
        }
        paired(f"table2_{axis}_effects", effects(wide, contrasts), fixed)

    few_note = "All F and their same-cohort Z/U/S comparisons are archived seed2025. SMD10 keeps the original eligible cohort."
    for name in ("table2_query", "table2_effects"):
        emit(f"{name}_seed2025", frame(prior / "tables" / f"{name}.csv"), few_note)
    mech = pd.concat([frame(prior / "sealed" / "mechanism.csv"), frame(source / "mechanism.csv")], ignore_index=True)
    mech["scenario"] = np.where(mech.noise.eq(.1), "platform", "short_response")
    columns = ["arm", "seed", "unit", "scenario", "comparison"]
    measures = ["AUC", "paired_mean", "win"]
    strata = mech.groupby(columns, as_index=False)[measures].mean()
    emit("table3_mechanisms", moments(strata, ("arm", "unit", "scenario", "comparison"), measures),
         "The original mechanism settings have prior development exposure. Known-receiver scores are diagnostic.")
    c_group = mech[mech.arm.isin(("C", CONTROL))]
    wide = c_group.pivot(index=["seed", "bank", "lag", "noise", "unit", "comparison"],
                         columns="arm", values=measures)
    deltas = effects(wide, {"C minus group mean": [("C", 1), (CONTROL, -1)]}, measures)
    deltas.to_csv(output / "table3_mechanism_strata_pairs.csv", index=False)
    vis = frame(source / "visibility.csv")
    numeric = vis.columns.difference(["arm", "seed", "bank", "lag", "noise", "edit", "mask_record_count"]).tolist()
    emit("table3_read_visibility", vis.groupby(["arm", "lag", "noise", "edit"], as_index=False)[numeric].mean(),
         "Observed in the receiver-hidden endpoint view. Average over banks and seeds; no mask or observation changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    collection = subcommands.add_parser("collect")
    collection.add_argument("--wait", action="store_true")
    publication = subcommands.add_parser("publish")
    publication.add_argument("--source", type=Path, default=DOCS / "sealed")
    publication.add_argument("--prior", type=Path, default=PRIOR_DOCS)
    publication.add_argument("--output", type=Path, default=DOCS / "tables")
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.wait)
    else:
        publish(args.source, args.prior, args.output)
