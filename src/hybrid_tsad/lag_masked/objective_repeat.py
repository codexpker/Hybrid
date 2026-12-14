"""Dependency queue for paired D objectives, no target labels in training or calibration."""

from functools import partial
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time

import torch
from .objective_source import ROOT, SEEDS
from .data import digest, write
from .innovation_train import load
from . import correspondence_train as train
from . import correspondence_predict as pred
from . import correspondence_evaluate as ev

TAGS = ("BaseU", "RelationU", "GenericU", "BaseS", "RelationS", "GenericS")


def read(p):
    return json.loads(p.read_text())


def checkpoint(folder, tag):
    return folder / tag / ("selected.pt" if tag == "Z" else "final.pt")


def ready(folder, tag):
    return (folder / tag / "done.json").exists()


def verify(folder, tag):
    meta = read(folder / tag / "done.json")
    path = checkpoint(folder, tag)
    sha = digest(path)
    assert sha == meta["selected_sha" if tag == "Z" else "checkpoint"] and meta[
        "seed"
    ] == int(folder.name)
    if tag != "Z":
        assert meta["parent"] == digest(checkpoint(folder, "Z"))
        assert meta["config"] == digest(folder / "real" / "fixed.json")
    return sha


def inputs():
    for d in (0, 1):
        for role in ["fit", "select"]:
            panel = pred.ROOT / "real" / f"{role}{d}.npz"
            assert digest(panel) == read(panel.with_suffix(".json"))["sha"]
    assert read(pred.ROOT / "RelationS" / "done.json")["pairs"] == [
        digest(pred.ROOT / "real" / f"fit{d}.npz") for d in (0, 1)
    ]


def calibrate(seed):
    folder = ROOT / str(seed)
    verify(folder, "Z")
    fixed = folder / "real" / "fixed.json"
    if fixed.exists():
        assert read(fixed)["parent"] == digest(checkpoint(folder, "Z"))
        return
    train.calibrate("real", seed, folder)


def claim(folder, name):
    try:
        (folder / (name + ".lock")).touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


def worker(lane):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == str(lane)
    torch.set_num_threads(1)
    inputs()
    # File claims are unique to a seed and job. A failed process retains its lock.
    order = SEEDS if lane % 2 == 0 else SEEDS[::-1]
    seeds = [(s, ROOT / str(s)) for s in order]
    while True:
        for seed, p in seeds:
            if (
                ready(p, "Z")
                and not (p / "real" / "fixed.json").exists()
                and claim(p, "fit_scale")
            ):
                print(seed, "calibrate", flush=True)
                calibrate(seed)
                break
        else:
            for tag in TAGS:
                for seed, p in seeds:
                    if (
                        (p / "real" / "fixed.json").exists()
                        and not ready(p, tag)
                        and claim(p, tag)
                    ):
                        print(seed, tag, "fit", flush=True)
                        train.run(tag, seed, p)
                        verify(p, tag)
                        break
                else:
                    continue
                break
            else:
                if all(
                    (p / "real" / "fixed.json").exists()
                    and all(ready(p, t) or (p / (t + ".lock")).exists() for t in TAGS)
                    for _, p in seeds
                ):
                    break
                time.sleep(6)

    def held(folder, tag):
        def select(t):
            sha = verify(folder, t)
            return load(checkpoint(folder, t))[0], sha

        if not (folder / "holdout" / (tag + ".json")).exists() and claim(
            folder, "hold_" + tag
        ):
            ev.holdout(tag, root=folder, select_model=select)

    for tag in ("Z", *TAGS):
        for _, p in seeds:
            if ready(p, tag):
                held(p, tag)
    for tag in (*TAGS[:3], "Z", *TAGS[3:]):
        for seed, p in seeds:
            while not ready(p, tag):
                time.sleep(6)
            verify(p, tag)
            held(p, tag)
            print(seed, tag, "score", flush=True)
            pred.run(tag, 0, 0, root_dir=p, model_path=checkpoint(p, tag))
    print("worker done", lane, flush=True)


def evaluate(seed):
    folder = ROOT / str(seed)
    resolver = partial(checkpoint, folder)
    table = folder / "tables"
    receipts = []
    hold = []
    for t in ("Z", *TAGS):
        sha = verify(folder, t)
        data = [read(p) for p in sorted((folder / "banks" / t).glob("*.json"))]
        assert len(data) == (1 if t.endswith("U") else 72) and all(
            v["model"] == sha for v in data
        )
        receipts += data
        hold.append(dict(tag=t, **read(folder / "holdout" / (t + ".json"))))
    ev.rank_parts(root_dir=folder, resolve=resolver)
    jobs = [
        (p.stem, "public") for p in sorted((pred.OLD / "banks/D/Z").glob("*.json"))
    ] + [("PSM", "query")]
    assert len(jobs) == 68
    with ProcessPoolExecutor(8) as pool:
        tables = list(
            pool.map(partial(ev.evaluate, root_dir=folder, resolve=resolver), jobs)
        )
    for name, parts in zip(("metrics", "events"), zip(*tables)):
        ev.save(name, [v for t in parts for v in t], table)
    ev.save("banks", receipts, table)
    ev.save("cost", hold, table)
    write(
        folder / "complete.json",
        dict(
            seed=seed,
            bank_count=len(receipts),
            tags=list(ev.TAGS),
            metrics=digest(table / "metrics.csv"),
        ),
    )


if __name__ == "__main__":
    job, value = sys.argv[1:]
    if job == "worker":
        worker(int(value))
    elif job == "evaluate" and int(value) in SEEDS:
        evaluate(int(value))
    else:
        raise ValueError(job)
