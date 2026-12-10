"""Validate sealed receiver-conditioned public scores and paired mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .external_comparison import sha
from .range_confirmation_results import distributions, frame
from .range_restoration_results import score_metrics
from .retained_results import METRICS, table
from .target_component_results import read

DOCS = Path("docs/experiments/lag_masked/range_restoration/receiver_visibility")
ARM = "C_receiver_conditioned"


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
    paths, mechanisms, timings, identities = [], [], [], {}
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
