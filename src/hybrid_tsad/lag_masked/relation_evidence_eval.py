"""Evaluate locked public and QUERY panels. Never called from training."""

from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np
import pandas as pd
from . import correspondence_evaluate as ev, generic_structure as gs
from .time_adapt_score import dest
from .relation_evidence_train import OUT, SEEDS, checked, branch, digest
from .data import write


def evaluate(pair):
    task, seed = pair
    if task.startswith("sk_"):
        seg = pd.read_csv(ev.SK / "segments.csv").iloc[int(task[3:])]
        if not seg.ranked:
            return [], []
        name = seg.file
        y = pd.read_csv(ev.RAW / name, sep=";").anomaly.to_numpy()
        domain = "SKAB"
    else:
        name = task
        y = ev.labels(task)
        domain = "SMD" if task.startswith("machine") else task
    root = gs.folder("real", "Time", seed)

    def resolve(_):
        return gs.location("real", "Time", seed, "G")

    base = ev.read(ev.OLD / "banks/D/Z" / (task + ".json"))
    chunks = []
    for p in sorted(
        OUT.glob("test_" + task + "_*.npy"), key=lambda p: int(p.stem.split("_")[-1])
    ):
        meta = ev.read(p.with_suffix(".json"))
        assert meta["input"] == base["input"] and meta["panels"] == base["panels"]
        if not chunks:
            end = origin = meta["start"]
        assert end == meta["start"]
        chunks.append(checked(p))
        end += len(chunks[-1])
    x = np.concatenate(chunks)
    assert len(x) == end - origin
    metrics, events = [], []
    for panel in ["public", "query"] if domain in ("PSM", "SMD") else ["public"]:
        a, b, s = ev.fetch("GenericS", task, panel, root_dir=root, resolve=resolve)
        assert [a, b] == base["panels"][panel] and origin <= a < b <= end
        raw = s[:, 0]
        if panel == "query":
            bank = dest(domain, seed, "S", task)
            info = ev.read(bank.with_suffix(".json"))
            assert info["model"] == digest(resolve(None)) and info["sha"] == digest(
                bank
            )
            assert a == info["start"] and b == info["stop"]
            exact = np.load(bank)["values"][:, 0].astype(float)
            np.testing.assert_allclose(raw, exact, atol=2e-5, rtol=2e-5)
            raw = exact
        z = x[a - origin : b - origin]
        values, cuts = {}, {}
        for stage in ["Z", "S", domain] if panel == "query" else ["S"]:
            cfg = ev.read(OUT / f"{seed}_{stage}.json")
            assert cfg["model"] == digest(resolve(None))
            v = branch(z, cfg)
            if stage == "S":
                values.update(
                    Time=raw,
                    Uniform=raw + cfg["k"] * branch(z, dict(cfg, weights=[0.25] * 4)),
                    Relation=v,
                )
                cuts.update(
                    dict(
                        zip(
                            ["Time", "Uniform", "Relation"],
                            [
                                cfg["thresholds"][k]
                                for k in ("base", "uniform", "relation")
                            ],
                        )
                    )
                )
            key = "E-" + ("U" if stage == domain else stage)
            values[key] = raw + cfg["k"] * v
            cuts[key] = cfg["thresholds"]["combined"]
        met, rows, _ = ev.assess(
            y[a:b],
            a,
            values,
            cuts,
            dict(task=task, file=name, domain=domain, panel=panel, seed=seed),
            True,
        )
        metrics.extend(met)
        events.extend(rows)
        path = OUT / f"score_{panel}_{task}_{seed}.npz"
        np.savez_compressed(path, **values)
        write(
            path.with_suffix(".json"),
            dict(
                start=a,
                stop=b,
                model=cfg["model"],
                sha=digest(path),
                input=base["input"],
            ),
        )
    return metrics, events


if __name__ == "__main__":
    start = time.monotonic()
    jobs = [
        (p.stem, s)
        for p in sorted((ev.OLD / "banks/D/Z").glob("*.json"))
        for s in SEEDS
    ]
    assert len(jobs) == 201
    results = [[], []]
    with ProcessPoolExecutor(max_workers=10) as pool:
        for i, part in enumerate(pool.map(evaluate, jobs)):
            for a, b in zip(results, part):
                a.extend(b)
            if i % 10 == 0:
                print(i, time.monotonic() - start)
    for k, v in zip(["metrics", "events"], results):
        pd.DataFrame(v).to_csv(OUT / (k + ".csv"), index=False)
    print("seconds", time.monotonic() - start)
