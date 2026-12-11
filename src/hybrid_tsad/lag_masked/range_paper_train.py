"""Run the registered target-normal factorial and matched F repetitions."""

import argparse
from dataclasses import dataclass
from itertools import product, zip_longest
from pathlib import Path
import socket
import time

import numpy as np
import torch

from . import engine as E
from .data import Target, digest, gather, tasks, write
from .model import W, evaluation_masks
from .range_confirmation import ConfirmationRun, F_COHORT
from .range_restoration import RangeExperiment, RUN, read

ROOT = Path("results/lag_masked_range_paper_v1")
SEEDS = (2025, 2026, 2027)
ARMS = ("A", "C")
STEPS = 2000
MICRO = 4


@dataclass(frozen=True)
class PaperRun(RangeExperiment):
    seed: int

    def endpoint(self, arm, stage, task=None):
        if stage == "source":
            original = RUN if self.seed == 2025 else ConfirmationRun(self.seed)
            return original.endpoint(arm, stage)
        return ROOT / "models" / str(self.seed) / arm / f"{stage}_{task}"

    def bank(self, arm, task, stage):
        return ROOT / "banks" / str(self.seed) / arm / task / stage

    def checkpoint(self, arm, stage, task=None):
        if stage == "Z":
            return self.endpoint(arm, "source") / "selected.pt"
        filename = "selected.pt" if stage in ("N", "scratch_N") else "final.pt"
        return self.endpoint(arm, stage, task) / filename


def jobs():
    all_tasks = tasks()
    assert len(all_tasks) == 30
    normal = product(all_tasks, SEEDS, ARMS, ("N", "scratch_N"))
    few = product(("PSM", "SWAT", *F_COHORT), SEEDS, ARMS,
                  ("F", "normal_support", "scratch_F"))
    for pair in zip_longest(few, normal):
        for job in pair:
            if job and (job[3] in ("N", "scratch_N") or job[1] != 2025
                        or job[2:] == ("A", "scratch_F")):
                yield job


@torch.no_grad()
def normal_select(model, x):
    ends = np.linspace(W - 1, len(x) - 1, min(256, len(x) - W + 1), dtype=np.int64)
    mask = evaluation_masks(x.shape[-1], "cuda")[0]
    loss = 0.0
    for start in range(0, len(ends), MICRO):
        batch = gather(x, ends[start:start + MICRO])
        loss += len(batch) * float(model(batch, mask[None].expand(len(batch), -1, -1))["loss"])
    return loss / len(ends)


def fit_normal(run, arm, mode, task):
    dst = run.endpoint(arm, mode, task)
    if (dst / "done.json").is_file():
        return
    target = Target(task)
    fit, select = target.normal()
    if min(len(fit), len(select)) < W:
        raise ValueError(f"{task}: normal FIT and SELECT both require an independent W192 window")
    plan = np.random.default_rng(run.seed + 7010000).integers(W - 1, len(fit), size=(STEPS, 16))
    dst.mkdir(parents=True, exist_ok=True)
    np.save(dst / "normal_plan.npy", plan)
    plan_sha = digest(dst / "normal_plan.npy")
    parent = run.checkpoint(arm, "Z")
    E.configure(run.seed)
    if mode == "scratch_N":
        model = run.model(arm).cuda()
        initialization = f"random architecture seed{run.seed}"
    else:
        model, _ = E.load(parent)
        initialization = digest(parent)
    model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    identity = dict(parent=initialization, plan=plan_sha)
    begin, curve = 0, []
    if (dst / "latest.pt").is_file():
        resume = torch.load(dst / "latest.pt", map_location="cpu", weights_only=False)
        assert all(resume[k] == v for k, v in identity.items())
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optimizer"])
        begin, curve = resume["step"], resume["curve"]
    else:
        E.save(dst / "initial.pt", model, opt, 0, **identity)
    best = min((row["normal_select"], row["step"]) for row in curve) if curve else (float("inf"), 0)
    start = time.perf_counter()
    for step in range(begin, STEPS + 1):
        if step % 200 == 0 and (not curve or step > curve[-1]["step"]):
            value = normal_select(model, select)
            row = dict(task=task, seed=run.seed, arm=arm, mode=mode, step=step, normal_select=value)
            curve.append(row)
            if (value, step) < best:
                best = value, step
                E.save(dst / "selected.pt", model, opt, step, **identity)
            E.save(dst / "latest.pt", model, opt, step, curve=curve, **identity)
            print(row, flush=True)
        if step == STEPS:
            break
        torch.manual_seed(run.seed * 1000000 + step * 10)
        opt.zero_grad(set_to_none=True)
        E.fit_batch(model, gather(fit, plan[step]), 1., MICRO, eval_training=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    write(dst / "done.json", dict(**identity, numeric=target.identity["numeric"],
          fit_points=len(fit), select_points=len(select), steps=STEPS, selected_step=best[1],
          selected_sha=digest(dst / "selected.pt"), source_replay=False,
          target_test_labels_read=False, seconds=time.perf_counter() - start))


def worker(number, workers):
    for index, (task, seed, arm, mode) in enumerate(jobs()):
        if index % workers != number:
            continue
        run = PaperRun(seed)
        out = run.bank(arm, task, mode)
        if (out / "receipt.json").is_file():
            continue
        tag = f"{seed}_{arm}_{mode}_{task}"
        try:
            if mode in ("N", "scratch_N"):
                fit_normal(run, arm, mode, task)
            else:
                E.train_target(seed, arm, mode, task, micro=MICRO, experiment=run)
            E.score_target(seed, arm, mode, task, batch=64, experiment=run)
        except Exception as error:
            write(ROOT / "errors" / f"{tag}.json",
                  dict(host=socket.gethostname(), error=repr(error)))
            print(tag, repr(error), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    cfg = parser.parse_args()
    worker(cfg.worker, cfg.workers)
