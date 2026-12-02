"""Export public result rows and hashes; keep raw windows, weights and score banks on the compute host."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from .local_evidence_metrics import rows
from .local_evidence_source import EDGE, OUT
from .native_v_conditioning import sha
from .timeradar_history_paper import PAPER, SMD, read
from .timeradar_history_smd import array_hash
from .trajectory_evaluation import save_rows
from .trajectory_experiment import dump


def export(w):
    out = w / OUT
    assert (out / "CPU_COMPLETE").is_file() and (out / "QUEUE_COMPLETE").is_file()
    directory = out / "published"
    directory.mkdir(exist_ok=True)
    entity = []
    banks = []
    endpoints = []
    receipts = []
    variances = []
    randomness = []
    binding = read(w / EDGE / "binding.json")
    paper = w / PAPER
    old = w / SMD
    assert (
        sha(old / "contract.json") == binding["source_contract"]
        and sha(old / "plans.npz") == binding["source_plans"]
    )
    with np.load(w / EDGE / "plans.npz") as edge_plan, np.load(old / "plans.npz") as native_plan:
        for key in ("source", "select", "replay"):
            np.testing.assert_array_equal(edge_plan[key], native_plan[key])
    for file in paper.glob("machine-*/F_native_full_normal_block/receipt.json"):
        native = read(file)
        support = read(file.parents[1] / "F_support_full_normal_block/support.json")
        assert (
            native["source"] == binding["native_source"]
            and native["support_plan"] == support["plan_sha256"]
        )
    parents = {
        r["entity"]: r
        for r in rows(old / "training_manifest.csv")
        if r["stage"] == "U" and r["arm"] == "native"
    }
    contract = read(old / "contract.json")["entities"]
    assert set(parents) == set(contract)
    references = {}
    for state in ("full", "initial"):
        head = torch.load(out / (state + ".pt"), weights_only=True, map_location="cpu")
        with np.load(out / f"replay_{state}.npz") as cache:
            h = torch.from_numpy(cache["cal"])
        old_delta = (
            head["cap"]
            * torch.nn.functional.linear(
                h, head["model"]["output.weight"], head["model"]["output.bias"]
            ).tanh()
        )
        references[state] = (h, old_delta)
    for d in sorted(["PSM", "SWAT", *contract]):
        path = out / "targets" / d
        entity += rows(path / "metrics.csv")
        if d in ("PSM", "SWAT"):
            entity += rows(path / "order_metrics.csv")
        for p in sorted(path.glob("*/receipt.json")):
            a = read(p)
            state = p.parent.name
            src = d in contract
            if state == "full" and src:
                assert parents[d]["source_checkpoint_sha256"] == binding["native_source"]
            if d in ("PSM", "SWAT"):
                parent_role = "unified" if state == "full" else "initial"
                for cache in (w / EDGE / "features" / parent_role / d).glob("*.json"):
                    rr = read(cache)
                    assert rr["parent"] == a["parent"] and rr["input_id"] == a["input_hash"]
            for mode, identity in a["scores"].items():
                file = p.parent / (mode + ".npz")
                assert identity == sha(file)
                with np.load(file) as b:
                    ix = b["index"]
                    np.testing.assert_array_equal(ix, b["available"])
                    np.testing.assert_array_equal(ix - 611, b["history_start"])
                    np.testing.assert_array_equal(ix - 99, b["current_start"])
                    assert np.all(np.diff(ix) == 1)
                banks.append(
                    dict(
                        task=d,
                        state=state,
                        method=mode,
                        bank=str(file.relative_to(w)),
                        sha256=identity,
                        first=int(ix[0]),
                        stop=int(ix[-1]) + 1,
                        points=len(ix),
                        index_sha256=array_hash(ix),
                        source=a["parent"],
                        head=a["head"],
                        input_sha256=a["input_hash"],
                        u_plan=a["u_plan"],
                    )
                )
                if (p.parent / (mode + ".pt")).exists():
                    r = read(p.parent / (mode + ".json"))
                    assert r["sha256"] == sha(p.parent / (mode + ".pt"))
                    weights = torch.load(
                        p.parent / (mode + ".pt"), weights_only=True, map_location="cpu"
                    )["model"]
                    h, old_delta = references[state]
                    shift = 0.5 * weights["shift"].tanh()
                    gain = 0.5 * weights["log_gain"].tanh()
                    adapted = (
                        weights["mu"]
                        + (h - weights["mu"] - weights["scale"] * shift) * (-gain).exp()
                    )
                    predicted = (
                        weights["cap"]
                        * torch.nn.functional.linear(
                            adapted, weights["output.weight"], weights["output.bias"]
                        ).tanh()
                    )
                    corr = rms = ""
                    if state == "full":
                        with np.load(p.parent / "Z.npz") as frozen, np.load(file) as fitted:
                            pos = np.searchsorted(frozen["index"], fitted["index"])
                            np.testing.assert_array_equal(frozen["index"][pos], fitted["index"])
                            before, after = frozen["score"][pos], fitted["score"]
                            corr = float(spearmanr(before, after).statistic)
                            rms = float(np.sqrt(np.mean((before - after) ** 2)))
                    endpoints.append(
                        dict(
                            source_cal_delta_RMS=float(
                                (predicted - old_delta).square().mean().sqrt()
                            ),
                            query_rank_correlation_to_Z=corr,
                            query_RMS_change=rms,
                            task=d,
                            state=state,
                            method=mode,
                            parent=a["parent"],
                            head=a["head"],
                            steps=r["steps"],
                            trainable=r["trainable"],
                            sha256=r["sha256"],
                            U_plan=a["u_plan"],
                            initial_loss=r["curve"][0][1],
                            final_loss=r["curve"][-1][1],
                            shift_norm=np.linalg.norm(r["shift"]),
                            log_gain_norm=np.linalg.norm(r["gain"]),
                        )
                    )
            receipts.append(
                dict(
                    task=d,
                    state=state,
                    seconds=a["seconds"],
                    peak_bytes=a["peak_bytes"],
                    train_points=a["train_points"],
                    support=a["support"],
                )
            )
    for p in sorted((out / "variance").glob("*/*/*.json")):
        r = read(p)
        variances.append(
            dict(task=p.parent.parent.name, **r, score_sha256=sha(p.with_suffix(".npz")))
        )
    for name, data in (
        ("entity", entity),
        ("banks", banks),
        ("endpoints", endpoints),
        ("targets", receipts),
        ("variance", variances),
    ):
        save_rows(directory / (name + ".csv"), data)
    support = rows(paper / "F_support_budget.csv")
    assert len(support) == 30 and sum(r["eligible"].lower() == "true" for r in support) == 12
    save_rows(directory / "support.csv", support)
    for state in ("full", "initial"):
        with np.load(out / f"replay_{state}.npz") as f:
            randomness.append(
                dict(
                    state=state,
                    head=str(f["head_sha"]),
                    windows=len(f["keys"]),
                    steps=len(f["plan"]),
                    cache=sha(out / f"replay_{state}.npz"),
                    key_hash=array_hash(f["keys"]),
                    plan=array_hash(f["plan"]),
                )
            )
    save_rows(directory / "replay.csv", randomness)

    # Linux birth timestamps on this host include import/launch and synchronization latency.
    # Queue costs include CPU joins in GPU workers. Do not charge those joins a second time.
    def span(start, finish):
        begin = float(subprocess.check_output(["stat", "-c", "%W", start], text=True))
        assert begin > 0 and finish.stat().st_mtime >= begin
        return finish.stat().st_mtime - begin

    earlier = {}
    log = out / "logs"
    for name, end in [
        ("source", out / "source.json"),
        ("probe", out / "probe_receipt.json"),
        ("check", out / "checks.json"),
        ("pilot", out / "pilot/machine-1-1/full/0.json"),
        ("v_first", out / "variance/machine-1-1/full/0.json"),
    ]:
        earlier[name] = span(log / (name + ".log"), end)
    for state in ("full", "initial"):
        earlier["reference_" + state] = span(
            log / f"reference_{state}.log", out / f"replay_{state}.npz"
        )
        for d in ("PSM", "SWAT"):
            name = f"target_{d}_{state}"
            earlier[name] = span(
                log / (name + ".log"), out / "targets" / d / state / "receipt.json"
            )
    logrows = [json.loads(line) for line in (out / "queue.jsonl").read_text().splitlines()]
    save_rows(directory / "queue.csv", logrows)
    cost = sum(earlier.values()) + sum(r["seconds"] for r in logrows)
    cpu = sum(read(p)["seconds"] for p in (out / "targets").glob("*/*eval.json"))
    dump(
        directory / "cost.json",
        dict(
            prior_A40_hours=10.2095189709,
            early_process_seconds=earlier,
            queue_process_seconds=sum(r["seconds"] for r in logrows),
            failed_queue_seconds=sum(r["seconds"] for r in logrows if r["code"]),
            new_A40_process_hours=cost / 3600,
            cumulative_hours=10.2095189709 + cost / 3600,
            cpu_metric_worker_seconds=cpu,
            peak_allocated_bytes=max(r["peak_bytes"] for r in variances),
            budget_hours=24,
            hardware="A40",
            timing="early periods include interpreter startup to receipt; queue includes startup, joins and worker polling",
        ),
    )
    assert cost / 3600 + 10.2095189709 <= 24
    dump(
        directory / "identity.json",
        dict(
            parent_binding=binding,
            head=sha(out / "full.pt"),
            head_initial=sha(out / "initial.pt"),
            native_U_train_manifest=sha(old / "training_manifest.csv"),
            native_QUERY_banks=sha(old / "bank_manifest.csv"),
            public_external=sha(paper / "public_entity.csv"),
            native_F=sha(paper / "F_entity.csv"),
            eligibility=sha(paper / "F_support_budget.csv"),
            probe_plan=sha(out / "probe_plan.json"),
            records=30,
            eligible_F=12,
        ),
    )
    import shutil

    for name in (
        "checks.json",
        "source.json",
        "source_curve.json",
        "source_select.json",
        "probe_plan.json",
        "probe_summary.csv",
        "probe_points.csv",
        "probe_receipt.json",
    ):
        shutil.copy2(out / name, directory / name)


if __name__ == "__main__":
    export(Path(sys.argv[1]).resolve())
