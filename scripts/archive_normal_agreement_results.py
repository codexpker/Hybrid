"""Publish compact numeric evidence from the completed study. Private banks stay local."""

import argparse
import json
import shutil
from pathlib import Path
from build_normal_agreement_results import build, rows, write


def read(p):
    return json.loads(p.read_text())


def dump(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def archive(w, out):
    source = w / "results/normal_agreement_target_v1"
    old = w / "results/local_evidence_v1/published"
    out.mkdir(exist_ok=True, parents=True)
    tasks = rows(old / "support.csv")
    shutil.copy2(old / "support.csv", out / "support.csv")
    valid = {
        (r["task"], state)
        for r in tasks
        for state in (
            ["full", "initial"] if r["eligible"].lower() == "true" else ["full"]
        )
    }
    assert len(valid) == 42
    all_metrics = []
    endpoints = []
    banks = []
    variances = []
    support = []
    identity = {}
    for d, state in sorted(valid):
        folder = source / "targets" / d / state
        t = read(folder / "train.json")
        identity[d, state] = t["input"]
        expected = ["U"] if state == "full" else ["F"]
        if state == "full" and t["support"]:
            expected += ["normal", "F"]
        for m in expected:
            rr = read(folder / (m + ".json"))
            assert rr["steps"] == (2000 if m == "U" else 240)
            endpoints.append(
                dict(
                    task=d,
                    state=state,
                    mode=m,
                    source_parent=t["parent"],
                    steps=rr["steps"],
                    b=rr["theta"][0],
                    beta1=rr["theta"][1],
                    beta2=rr["theta"][2],
                    initial_b=rr["source"][0],
                    initial_beta1=rr["source"][1],
                    initial_beta2=rr["source"][2],
                    first_loss=rr["curve"][0][1],
                    last_loss=rr["curve"][-1][1],
                    endpoint_sha256=__import__("hashlib")
                    .sha256((folder / (m + ".json")).read_bytes())
                    .hexdigest(),
                    plan=t["u_plan"],
                    source_mapping=rr["condition"],
                    replay=rr["replay"],
                    train_gram=t["gram"],
                )
            )
        all_metrics.extend(rows(folder / "metrics.csv"))
        ev = read(folder / "eval.json")
        if ev["variance_check"]:
            variances.append(dict(task=d, **ev["variance_check"]))
        for p in sorted(folder.glob("bank_*.json")):
            r = read(p)
            banks.append(
                dict(
                    task=d,
                    state=state,
                    part=r["part"],
                    parts=r["parts"],
                    points=r["points"],
                    new_forwards=r["new_forwards"],
                    reused=r["reused"],
                    bank=r["bank"],
                    input=r["input"],
                    parent=r["parent"],
                    condition=r["condition"],
                    peak=r["peak"],
                    seconds=r["seconds"],
                )
            )
        support.append(
            dict(
                task=d,
                state=state,
                input=t["input"],
                public=t["public"],
                query=t["query"],
                train_keys=t["keys"],
                train_count=t["windows"],
                u_plan=t["u_plan"],
                f_plan=json.dumps(t["support"], sort_keys=True),
                seconds=t["seconds"],
            )
        )
    assert len(endpoints) == 66
    reusable = {
        "Z",
        "U",
        "F",
        "native_Z",
        "native_U",
        "native_F",
        "official",
        "LEFT",
        "DADA",
        "TimeRCD",
        "PCA",
        "Level deviation",
    }
    for row in rows(old / "entity.csv"):
        if row["method"] not in reusable and not row["method"].startswith("CATCH"):
            continue
        if row["method"] in ("Z", "U", "F"):
            row["method"] = "archived_local_" + row["method"]
        all_metrics.append(row)
    write(out / "entity.csv", all_metrics)
    write(out / "endpoints.csv", endpoints)
    write(out / "banks.csv", banks)
    write(out / "plans.csv", support)
    write(out / "variance_check.csv", variances)
    for name in ("raw_probe.csv", "raw_probe_points.csv"):
        shutil.copyfile(source / name, out / name)
    for state in ("full", "initial"):
        for name in ("condition", "identity"):
            shutil.copyfile(
                source / state / (name + ".json"), out / (state + "_" + name + ".json")
            )
    shutil.copyfile(source / "full/raw.json", out / "raw_condition.json")
    for p in sorted(source.glob("pilot_*.json")):
        shutil.copyfile(p, out / p.name)
    shutil.copyfile(source / "queue.jsonl", out / "queue.jsonl")
    cost = []
    for p in sorted((source / "logs").glob("*.time")):
        category = (
            "pilot"
            if p.stem.startswith(("check", "pilot"))
            else "source" if p.stem.startswith("source") else "extraction"
        )
        value = p.read_text().strip().splitlines()
        cost.append(
            dict(
                stage=category,
                job=p.stem,
                seconds=float(value[-1]),
                failed=int(any("non-zero" in v for v in value[:-1])),
            )
        )
    write(out / "gpu_process_seconds.csv", cost)
    cpu_adapt = sum(float(p.read_text()) for p in (source / "logs").glob("*adapt.cpu"))
    cpu_eval = sum(
        read(source / "targets" / d / s / "eval.json")["seconds"] for d, s in valid
    )
    hours = sum(r["seconds"] for r in cost) / 3600
    assert 16.42555237445594 + hours <= 24
    dump(
        out / "cost.json",
        dict(
            previous_A40_hours=16.42555237445594,
            new_A40_hours=hours,
            total_A40_hours=16.42555237445594 + hours,
            remaining_A40_hours=24 - 16.42555237445594 - hours,
            gpu_failures_hours=sum(r["seconds"] for r in cost if r["failed"]) / 3600,
            cpu_adaptation_process_seconds=cpu_adapt,
            cpu_evaluation_worker_seconds=cpu_eval,
            raw_probe_CPU_seconds=float((source / "logs/raw.cpu").read_text()),
            private_target_shards=len(banks),
            public_stream_new_forwards=sum(r["new_forwards"] for r in banks),
            adaptation_train_forwards=sum(r["train_count"] for r in support),
        ),
    )
    build(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("workspace", type=Path)
    a.add_argument("output", type=Path)
    args = a.parse_args()
    archive(args.workspace, args.output)
