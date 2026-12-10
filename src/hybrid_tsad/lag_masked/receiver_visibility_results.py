"""Validate sealed receiver-conditioned public scores and paired mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .external_comparison import sha
from .range_confirmation_results import distributions, frame
from .range_restoration_results import score_metrics
from .retained_results import METRICS, table
from .target_component_results import read

DOCS = Path("docs/experiments/lag_masked/range_restoration/receiver_visibility")
ARM = "C_receiver_conditioned"


def paired_mechanism_scores(files):
    from .receiver_visibility import BANKS, COMPARISONS, paired_auc, quantiles

    rng = np.random.default_rng(2026121009)
    rows = []
    for bank, _, _ in BANKS:
        samples = rng.integers(96, size=(2000, 96))
        # The same base index is resampled across pulse strata and methods.
        for scenario, pairs, prefixes in (
                ("pulse", COMPARISONS, [f"{bank}_{lag}_{noise}" for lag in (4, 8, 16) for noise in (.04, .4)]),
                ("platform", (("violation", "propagated"), ("propagated", "clean")), [f"{bank}_platform"])):
            for pos, neg in pairs:
                for other in ("C", "A", "group_mean"):
                    results = []
                    for prefix in prefixes:
                        names = [f"{prefix}_{edit}_system" for edit in (pos, neg)]
                        a, b = (files[ARM][name] for name in names)
                        c, d = (files[other][name] for name in names)
                        delta = (a - b) - (c - d)
                        original = np.arange(96)
                        results.append((paired_auc(a, b, original) - paired_auc(c, d, original),
                                        paired_auc(a, b, samples) - paired_auc(c, d, samples),
                                        delta.mean(), delta[samples].mean(1)))
                    auc_lo, auc_hi = quantiles(np.mean([r[1] for r in results], axis=0))
                    margin_lo, margin_hi = quantiles(np.mean([r[3] for r in results], axis=0))
                    rows.append(dict(bank=bank, scenario=scenario, comparison=f"{pos}-{neg}",
                        contrast=f"receiver-conditioned C minus {other}",
                        AUC_delta=np.mean([r[0] for r in results]), AUC_lo=auc_lo, AUC_hi=auc_hi,
                        paired_margin_delta=np.mean([r[2] for r in results]),
                        margin_lo=margin_lo, margin_hi=margin_hi))
    return pd.DataFrame(rows)


def collect():
    from .data import write
    from .range_confirmation import ROOT as PRIOR
    from .range_restoration import RUN
    from .range_u_repeat import RepeatRun
    from .receiver_visibility_fit import ROOT, SEED, REVISION, job_name, jobs

    frozen = frame(PRIOR / "published" / "entity.csv")
    reference = frozen[frozen.seed.eq(SEED) & frozen.panel.eq("public") &
                       frozen.arm.isin(("A", "C")) & frozen["mode"].eq("Z")].copy()
    axes = reference[["axis", "task", "panel", "start", "stop", "positives"]].drop_duplicates()
    original = {(r.task, r.panel): (r.start, r.stop, r.positives)
                for r in axes[axes.axis.eq("original")].itertuples()}
    catch = {(r.task, r.panel): (r.start, r.stop)
             for r in axes[axes.axis.eq("CATCH_common")].itertuples()}
    assert len(original) == len(catch) == 30
    raw = tuple(jobs())
    assert len(raw) == 35
    selected = sha(REVISION.checkpoint(ARM, "Z"))
    paths, mechanisms, timings, identities, mechanism_scores = [], [], [], {}, {}
    checks = read(ROOT / "preflight.json")
    assert checks["reuse_A"] == sha(RUN.checkpoint("A", "Z")) and checks["frozen_C"] == sha(RUN.checkpoint("C", "Z"))
    for job, output, _ in raw:
        kind, seed, arm, mode, task = job
        assert seed == SEED
        name = job_name(job)
        end = read(ROOT / "queue" / (name + ".run.json"))
        meta = read(output)
        assert end["returncode"] == 0 and end["produced"] and meta["seed"] == seed
        timings.append({k: v for k, v in end.items() if k != "pid"})
        identities[name] = meta
        if kind == "fit":
            assert meta["arm"] == arm and meta["selected_sha"] == selected
            assert meta["steps"] == 4000 and meta["selected"] in range(0, 4001, 200)
            assert meta["plan"] == checks["source_plan"] and sha(Path(meta["parent"])) == checks["parent_warm"]
        elif kind == "score":
            assert meta["parent"] == selected and set(meta["input"]["panels"]) == {"public"}
            assert meta["task"] == task and meta["window"] == 192 and meta["mask_pairs"] == 5
            assert not meta["intervention"]
            paths.append(output.parent)
        else:
            checkpoint = REVISION.checkpoint(arm, "Z") if arm == ARM else RepeatRun(seed).checkpoint(arm, "Z")
            assert meta["checkpoint"] == sha(checkpoint) and meta["scores"] == sha(output.with_name("scores.npz"))
            assert not meta["known_identity_used_in_deployment"]
            rows = frame(output.with_name("metrics.csv")).assign(arm=arm, seed=seed)
            assert len(rows) == 80
            mechanisms.append(rows)
            with np.load(output.with_name("scores.npz")) as bank:
                mechanism_scores[arm] = {key: bank[key] for key in bank if key.endswith("_system")}
    assert len(paths) == 30 and len(mechanisms) == 4
    with ProcessPoolExecutor(max_workers=8) as pool:
        observed = pool.map(score_metrics, [(p, original, catch) for p in paths])
        new = pd.DataFrame([r for batch in observed for r in batch])
    assert len(new) == 60 and new.AP_ROC_check.max() < 1e-14
    new["domain"] = new.task.where(~new.task.str.startswith("machine-"), "SMD")
    new["training"] = "Normal TEP+HAI source; receiver-conditioned masks; archived target preprocessing"
    published = ROOT / "published"
    published.mkdir(exist_ok=True)
    for name, rows in (("entity", pd.concat([reference, new], ignore_index=True)),
                       ("mechanisms", pd.concat(mechanisms, ignore_index=True)),
                       ("mechanism_pairs", paired_mechanism_scores(mechanism_scores)),
                       ("timing", pd.DataFrame(timings))):
        rows.to_csv(published / f"{name}.csv", index=False)
    write(published / "identity.json", dict(checks=checks, jobs=identities, checkpoint=selected))


def publish(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    numbers = frame(source / "strata.csv")
    main = numbers[numbers.stratum.eq("all")]
    totals = ["clean_mse", "system_auc", "receiver_auc", "system_pair_delta", "receiver_pair_delta"]
    note = ("Fixed C scoring embedding. Means across lag/noise strata. Exact strata and paired "
            "record bootstrap intervals are in sealed/strata.csv.\n\n")
    table(destination, "four_cells", main.groupby(["bank", "scenario", "comparison", "cell"],
                                                     as_index=False)[totals].mean(), note=note)
    if not (source / "entity.csv").is_file():
        return
    entity = frame(source / "entity.csv")
    assert len(entity) == 180 and not entity.duplicated(["axis", "task", "arm"]).any()
    assert entity.groupby(["axis", "arm"]).task.nunique().eq(30).all()
    note = ("Matched network seed 2025. SMD is the equal-device mean over all 28 machines. "
            "This revision was evaluated on public Z only.\n\n")
    for axis in ("original", "CATCH_common"):
        part = entity[entity.axis.eq(axis)]
        public = part.groupby(["domain", "arm", "training"], as_index=False)[METRICS].mean()
        public["devices"] = public.domain.map({"SMD": 28, "PSM": 1, "SWAT": 1})
        table(destination, "public_" + axis, public, note=note)
        wide = part.pivot(index=["domain", "task"], columns="arm", values=METRICS)
        matches = []
        for native in ("A", "C"):
            values = pd.DataFrame({m: wide[m][ARM] - wide[m][native] for m in METRICS}).reset_index()
            matches.append(values.assign(contrast=f"Receiver-conditioned C minus {native}"))
        pairs = pd.concat(matches, ignore_index=True)
        pairs.to_csv(destination / f"public_device_pairs_{axis}.csv", index=False)
        table(destination, f"public_paired_{axis}", distributions(pairs, ["domain", "contrast"]), note=note)
    mechanisms = frame(source / "mechanisms.csv")
    mechanisms["scenario"] = mechanisms.noise.eq(.1).map({True: "platform", False: "pulse"})
    summary = mechanisms.groupby(["bank", "scenario", "arm", "unit", "comparison"],
                                  as_index=False)[["AUC", "paired_mean", "win"]].mean()
    table(destination, "mechanisms", summary, note="Same two fixed banks and original edit strengths. "
          "Known-receiver outcomes are diagnostic. Each learned model uses its own deployed score.\n\n")
    table(destination, "mechanism_pairs", frame(source / "mechanism_pairs.csv"), note="Paired system-score "
          "differences. Percentile intervals resample shared base records, not masks.\n\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("collect")
    output = actions.add_parser("publish")
    output.add_argument("--source", type=Path, default=DOCS / "sealed")
    output.add_argument("--output", type=Path, default=DOCS / "tables")
    options = parser.parse_args()
    if options.action == "collect":
        collect()
    else:
        publish(options.source, options.output)
