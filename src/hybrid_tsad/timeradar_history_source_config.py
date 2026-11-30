"""Score fixed TimeRadar source configurations without training or selecting weights."""

import argparse
from pathlib import Path

import torch

from .native_v_conditioning import sha
from .timeradar_history_paper import read, score_target, scoring_input
from .timeradar_history_smd import array_hash
from .timeradar_history_source_budget import references
from .trajectory_experiment import dump


BASE_COMMIT = "e9e01d1a566c8c5a73c1fbc1cf52950be5cd6074"
ARCHIVE = Path("results/timeradar_history_source_budget_v1")
TASK_PARTS = {"PSM": 4, "SWAT": 24}
SELECTED = {
    "tep_smd": {240: {"native": 240, "history": 240}, 1920: {"native": 1920, "history": 1920}},
    "tep_hai": {240: {"native": 240, "history": 240}, 1920: {"native": 1920, "history": 1880}},
}


def prepare(workspace, out):
    torch.set_num_threads(1)
    bindings = []
    for fold, budgets in SELECTED.items():
        for budget, arms in budgets.items():
            for arm, selected_step in arms.items():
                root = (references(workspace, fold, arm)[0] if budget == 240
                        else workspace / ARCHIVE / fold / "source" / arm)
                path = root / "selected.pt"
                receipt = read(root / "receipt.json")
                assert receipt["steps"] == budget and receipt["selected_step"] == selected_step
                assert receipt["sha256"] == sha(path)
                state = torch.load(path, weights_only=True, map_location="cpu")
                assert state["step"] == selected_step and state["arm"] == arm
                select = read(root / "select.json")
                assert min(select, key=lambda r: (r["copy"], r["step"]))["step"] == selected_step
                bindings.append(dict(source_fold=fold, source_budget=budget, arm=arm,
                    source_selected_step=selected_step, checkpoint_sha256=receipt["sha256"],
                    source_plan_sha256=receipt["plan_sha256"],
                    checkpoint_path=path.relative_to(workspace).as_posix(),
                    checkpoint_receipt_sha256=sha(root / "receipt.json")))
    targets = {}
    for task, parts in TASK_PARTS.items():
        x, origin, public = scoring_input(workspace, task, "public")
        q, query_origin, query = scoring_input(workspace, task, "F")
        offset = query_origin - origin
        assert public[0] <= query[0] <= query[1] <= public[1] and query[0] - 611 >= query_origin
        assert offset >= 0 and array_hash(x[offset:offset + len(q)]) == array_hash(q)
        targets[task] = dict(parts=parts, public_axis=list(public), query_axis=list(query),
            public_origin=origin, query_origin=query_origin, public_input_sha256=array_hash(x),
            query_input_sha256=array_hash(q))
    lock = dict(base_commit=BASE_COMMIT, new_score_source_fold="tep_hai",
                checkpoints=bindings, targets=targets,
                archived_entity_sha256=sha(workspace / ARCHIVE / "entity.csv"))
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / "source_config_lock.json"
    if lock_path.is_file():
        assert read(lock_path) == lock
    else:
        dump(lock_path, lock)


def binding(lock, fold, budget, arm):
    matches = [r for r in lock["checkpoints"]
               if (r["source_fold"], r["source_budget"], r["arm"]) == (fold, budget, arm)]
    assert len(matches) == 1
    return matches[0]


def bank_root(out, fold, budget):
    return out / fold / str(budget)


def score(workspace, out, task, fold, budget, arm, part):
    lock = read(out / "source_config_lock.json")
    assert fold == lock["new_score_source_fold"]
    bind = binding(lock, fold, budget, arm)
    target = lock["targets"][task]
    assert 0 <= part < target["parts"]
    path = workspace / bind["checkpoint_path"]
    assert sha(path) == bind["checkpoint_sha256"]
    identity = {k: bind[k] for k in ("source_fold", "source_budget", "source_selected_step",
                                    "source_plan_sha256")}
    identity.update(target_task=task, evaluation_panel="public_endpoint")
    score_target(workspace, bank_root(out, fold, budget), task, arm, "public",
                 part, target["parts"], checkpoint_path=path, identity=identity,
                 expected_input_sha256=target["public_input_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("workspace", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--task", choices=TASK_PARTS)
    parser.add_argument("--fold", choices=SELECTED)
    parser.add_argument("--budget", type=int, choices=(240, 1920))
    parser.add_argument("--arm", choices=("native", "history"))
    parser.add_argument("--part", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.workspace, args.out)
    else:
        score(args.workspace, args.out, args.task, args.fold, args.budget, args.arm, args.part)
