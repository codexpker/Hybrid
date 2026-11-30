"""Run only the eight fixed TEP+HAI model/target scoring combinations."""

import argparse
import json
from pathlib import Path
import sys

from run_timeradar_history_source_budget import run_jobs


def run(workspace, out):
    lock = json.loads((out / "source_config_lock.json").read_text())
    jobs = [(r["source_fold"], r["source_budget"], r["arm"], task, part)
            for task, spec in lock["targets"].items()
            for part in range(spec["parts"])
            for r in lock["checkpoints"] if r["source_fold"] == lock["new_score_source_fold"]]
    assert len(jobs) == 112 and len({job[:-1] for job in jobs}) == 8

    def command_for(job):
        fold, budget, arm, task, part = job
        return [sys.executable, "-u", "-m", "hybrid_tsad.timeradar_history_source_config", "score",
                str(workspace), str(out), "--fold", fold, "--budget", str(budget), "--arm", arm,
                "--task", task, "--part", str(part)]

    run_jobs(workspace, out, jobs, lambda job: True, command_for)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.workspace.resolve(), args.out.resolve())
