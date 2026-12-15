"""Stream public test scores and evaluate immutable sharded banks."""

from concurrent.futures import ProcessPoolExecutor
import sys
import time
import torch
from . import correspondence_evaluate as ev
from .generic_structure import (
    ROOT,
    SEEDS,
    get,
    location,
    folder,
    pred,
    read,
    digest,
    write,
)
from .objective_repeat import claim

JOBS = [
    (name, seed, s)
    for s in ("Z", "G")
    for name in ("Own", "Time")
    for seed in SEEDS
    if location("real", name, seed, s).is_relative_to(ROOT)
]


def tag(stage):
    return "Z" if stage == "Z" else "GenericS"


def ready(job):
    path = location("real", *job)
    return path.with_name("done.json").is_file()


def bank_dir(name, seed, stage):
    return folder("real", name, seed) / "banks" / tag(stage)


def done(job):
    return len(list(bank_dir(*job).glob("*.json"))) == 72


def stream(lane):
    assert len(JOBS) == 11
    torch.set_num_threads(1)
    while True:
        todo = [j for j in JOBS if not done(j)]
        if not todo:
            return
        for j in todo[lane % len(todo) :] + todo[: lane % len(todo)]:
            if not ready(j):
                continue
            name, seed, stage = j
            dest = folder("real", name, seed)
            idx = tag(stage)
            if claim(dest, "hold_" + idx):
                ev.holdout(idx, root=dest, select_model=lambda _: get("real", *j))
            b = bank_dir(*j)
            if len(list(b.glob("*.json"))) + len(list(b.glob("*.claim"))) >= 72:
                continue
            print("score", j, flush=True)
            pred.run(idx, 0, 0, root_dir=dest, model_path=location("real", *j))
            break
        else:
            time.sleep(12)


def evaluate(job):
    name, seed, s = job
    ck = location("real", *job)
    meta = read(ck.with_name("done.json"))
    assert meta["selected_sha" if s == "Z" else "checkpoint"] == digest(ck)
    jobs = [(p.stem, "public") for p in sorted((pred.OLD / "banks/D/Z").glob("*.json"))]
    assert len(jobs) == 67
    banks = [read(p) for p in sorted(bank_dir(*job).glob("*.json"))]
    assert len(banks) == 72
    for r in banks:
        ref = read(pred.OLD / "banks/D/Z" / (r["task"] + ".json"))
        assert (
            r["model"] == digest(ck)
            and r["input"] == ref["input"]
            and r["panels"] == ref["panels"]
        )
    return jobs, banks


def metric(arg):
    job, task = arg
    name, seed, s = job
    root = folder("real", name, seed)
    return ev.evaluate(
        task, root_dir=root, resolve=lambda _: location("real", *job), tags=[tag(s)]
    )


def collect():
    table = ROOT / "tables"
    table.mkdir(exist_ok=True)
    pending = list(JOBS)
    with ProcessPoolExecutor(6) as pool:
        while pending:
            for job in pending:
                name, seed, s = job
                prefix = f"{name}{seed}{s}"
                if (table / (prefix + ".json")).exists():
                    pending.remove(job)
                    break
                if (
                    not done(job)
                    or not (
                        folder("real", name, seed) / "holdout" / (tag(s) + ".json")
                    ).exists()
                ):
                    continue
                tasks, banks = evaluate(job)
                out = list(pool.map(metric, [(job, t) for t in tasks]))
                for key, rows in zip(["metrics", "events"], zip(*out)):
                    data = [
                        dict(v, mode=name, seed=seed, stage=s)
                        for block in rows
                        for v in block
                    ]
                    if key == "metrics":
                        assert len(data) == 64
                    ev.save(prefix + "_" + key, data, table)
                write(table / (prefix + ".json"), banks)
                print(prefix, "sealed", flush=True)
                pending.remove(job)
                break
            else:
                time.sleep(12)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        stream(int(sys.argv[1]))
