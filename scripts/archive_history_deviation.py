"""Collect shareable receipts from a completed development run, without copying model data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def birth(path):
    return int(subprocess.check_output(["stat", "-c", "%W", str(path)], text=True))


def collect(run, log_dir, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if not read(run / "queue_status.json")["complete"]:
        raise ValueError("The extraction queue is incomplete")
    for name in ("metrics.csv", "bank_manifest.csv", "axes.json", "probe.csv", "probe_metrics.csv"):
        shutil.copyfile(run / name, dest / name)

    checkpoints, selection, curves = [], [], []
    for arm in ("full", "null"):
        folder = run / "source" / arm
        receipt = read(folder / "receipt.json")
        assert receipt["sha256"] == digest(folder / "selected.pt")
        rows = read(folder / "select.json")
        chosen = min(rows, key=lambda r: (r["copy"], r["step"]))
        assert chosen["step"] == receipt["selected_step"]
        checkpoints.append({**receipt, "first_update": read(folder / "first_update.json")})
        selection.extend(dict(arm=arm, **r) for r in rows)
        curves.extend(dict(arm=arm, **r) for r in read(folder / "curve.json"))
    (dest / "source_receipts.json").write_text(json.dumps(checkpoints, indent=2) + "\n")
    write_rows(dest / "source_select.csv", selection)
    write_rows(dest / "source_training.csv", curves)
    workspace = log_dir.resolve().parents[1]
    old_run = workspace / "results" / "timeradar_history_development_v1"
    contract = read(old_run / "contract.json")
    assert contract["plan_sha256"] == digest(old_run / "plans.npz")
    assert all(r["plan"] == contract["plan_sha256"] for r in checkpoints)
    identities = dict(official_weights=contract["parent"], project_seed=contract["seed"],
                      source_plan=contract["plan_sha256"], input_contract=digest(old_run / "contract.json"),
                      copy_only_checkpoint=digest(old_run / "source/history/selected.pt"))
    supports = []
    for domain in ("PSM", "SWAT"):
        path = workspace / "results/timeradar_history_frozen_u_v1" / domain / "F_support_full_normal_block"
        record = read(path / "support.json")
        assert record["plan_sha256"] == digest(path / "plan.npz")
        assert record["inputs_sha256"] == digest(path / "inputs.npz")
        supports.append({key: record[key] for key in ("domain", "abnormal_event", "normal_support",
            "anomaly_label_points", "normal_label_points", "additional_unlabeled_history_points",
            "positive_endpoints", "normal_endpoints", "plan_sha256", "inputs_sha256")})
    identities["support"] = supports
    (dest / "identities.json").write_text(json.dumps(identities, indent=2) + "\n")

    features = []
    for path in sorted((run / "features").glob("*/*/*.json")):
        arm, role, _ = path.relative_to(run / "features").parts
        row = read(path)
        features.append(dict(arm=arm, role=role, path=path.with_suffix(".npz").relative_to(run), **row))
    write_rows(dest / "feature_manifest.csv", features)
    assert len({f["parent"] for f in features}) == 4
    adaptations, updates = [], []
    for path in sorted((run / "adapt").glob("*/*/*/receipt.json")):
        domain, arm, mode, _ = path.relative_to(run / "adapt").parts
        row = read(path)
        assert row["sha256"] == digest(path.with_name("metric.npz"))
        assert row["steps"] == (2000 if mode == "U" else 240)
        updates.extend(dict(domain=domain, arm=arm, mode=mode, **r) for r in row.pop("curve"))
        adaptations.append(dict(domain=domain, arm=arm, **row))
    assert len(adaptations) == 12
    write_rows(dest / "adaptation.csv", adaptations)
    write_rows(dest / "adaptation_curves.csv", updates)
    write_rows(dest / "calibration.csv", [dict(arm=arm, **read(run / f"scale_{arm}.json"))
                                          for arm in ("full", "null", "copy", "initial")])
    t0 = birth(log_dir / "run.log")
    assert t0 > 0
    gpu_queue_wall = (run / "queue_status.json").stat().st_mtime - t0
    probe_text = (log_dir / "probe.log").read_text()
    probe_seconds = float(next(line.split()[-1] for line in probe_text.splitlines()
                               if line.startswith("Probe seconds ")))
    # Include the probe import/startup and its wait (at most one poll) conservatively.
    probe_bound = max(probe_seconds, (run / "probe_metrics.csv").stat().st_mtime -
                      (run / "queue_status.json").stat().st_mtime)
    scale_paths = list(run.glob("scale_*.json"))
    cpu_after_first_scale_seconds = ((run / "metrics.csv").stat().st_mtime -
                                     min(p.stat().st_mtime for p in scale_paths))
    costs = dict(source_seconds=sum(r["seconds"] for r in checkpoints),
                 feature_seconds=sum(r["seconds"] for r in features),
                 feature_windows=sum(r["points"] for r in features),
                 target_score_windows=sum(r["points"] for r in features if r["role"] in ("PSM", "SWAT")),
                 feature_shards=len(features), probe_windows=3*32*5, probe_seconds=probe_seconds,
                 peak_allocated_bytes=max(r["peak_bytes"] for r in checkpoints + features),
                 four_lane_wall_seconds=gpu_queue_wall, probe_allocation_seconds_bound=probe_bound,
                 total_A40_hours_upper_bound=(4*gpu_queue_wall + probe_bound)/3600,
                 adaptation_cpu_seconds=sum(r["seconds"] for r in adaptations),
                 cpu_wall_first_scale_to_metrics_seconds=cpu_after_first_scale_seconds,
                 failed_queue_jobs=len(read(run / "queue_status.json")["failed"]))
    (dest / "cost.json").write_text(json.dumps(costs, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "log_dir", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    collect(args.run, args.log_dir, args.dest)
