"""Use the unchanged Balanced Interaction scoring, ranks, files and blocks."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from time import monotonic, sleep
import numpy as np
import pandas as pd
from ..fusion_evaluate import RAW, labels
from ..time_generic_attribution import real as old
from ..time_generic_attribution.banks import get, hold, jobs, paths
from ..time_generic_attribution.design import put, info, digest
from ..balanced_interaction.design import SEEDS, ARCHIVE
from ..balanced_interaction.score import Endpoint
from ..balanced_interaction.evaluate import panel_eval
from .score import ROOT, Case
from .tables import PAIR, ARMS

TABLES = ROOT / "release"
TABLES.mkdir(exist_ok=True, parents=True)
CACHE = ROOT / "posthoc"
CELLS = [
    Endpoint("real", s, a) if a == "Normal" else Case(s, a) for s in SEEDS for a in ARMS
]


def evaluate(task, cache=CACHE, cells=CELLS, pairs=PAIR):
    start = monotonic()
    _, ref, seg = next(q for q in jobs() if q[0] == task)
    file = seg.file if seg else task
    raws = {}
    out = defaultdict(list)
    for c in cells:
        for path in paths(c, task):
            assert info(path)["tag"] == c.tag
        raws[c], logs = get(c, task, ref, True)
        for r in logs:
            r.pop("representation")
            r["arm"] = r.pop("objective")
            out["scores"].append(r)
    assert all(list(r) == list(raws[cells[0]]) for r in raws.values())
    positive = (
        pd.read_csv(RAW / file, sep=";").anomaly.to_numpy() if seg else labels(task)
    ) > 0
    tmp = cache / task
    tmp.mkdir(parents=True, exist_ok=True)
    arrays = {}
    if seg is None or seg.ranked:
        for panel in raws[cells[0]]:
            a, b = ref["panels"][panel]
            arrays[panel] = panel_eval(
                task, file, panel, raws, positive, a, b, out, cells, pairs
            )
        np.savez_compressed(tmp / "resample.npz", **arrays)
    else:
        a, b = ref["panels"]["public"]
        assert np.unique(positive[a:b]).size == 1
    for name, rows in out.items():
        put(tmp / (name + ".csv"), rows)
    duration = monotonic() - start
    (tmp / "complete.json").write_text(
        json.dumps(dict(seconds=duration, panels=list(arrays))), encoding="utf8"
    )
    return task, round(duration, 1)


def ready(task, cells=CELLS):
    for c in cells:
        if not (c.work / "holdout" / (c.tag + ".json")).exists():
            return False
        if task == "SWAT":
            if not all((c.banks / f"SWAT_{i}of6.json").exists() for i in range(6)):
                return False
        elif not (c.banks / (task + ".json")).exists():
            return False
    return True


def queue(
    workers,
    *,
    cache=CACHE,
    cells=CELLS,
    pairs=PAIR,
    tables=TABLES,
    arms=ARMS,
    archived=("Normal",),
    n_models=6,
    interaction=False,
):
    tables.mkdir(exist_ok=True, parents=True)
    todo = [t for t, _, _ in jobs() if not (cache / t / "complete.json").exists()]
    with ProcessPoolExecutor(workers) as pool:
        active = {}
        while todo or active:
            for task, f in list(active.items()):
                if f.done():
                    print(*f.result(), flush=True)
                    del active[task]
            for task in todo.copy():
                if len(active) >= workers:
                    break
                if ready(task, cells):
                    active[task] = pool.submit(evaluate, task, cache, cells, pairs)
                    todo.remove(task)
            if active or todo:
                sleep(6)
    collect(cache, tables, cells, pairs, arms, archived, n_models, interaction)


def collect(
    cache=CACHE,
    tables=TABLES,
    cells=CELLS,
    pairs=PAIR,
    arms=ARMS,
    archived=("Normal",),
    n_models=6,
    interaction=False,
):
    frames = defaultdict(list)
    times = []
    for t, _, seg in jobs():
        sub = cache / t
        meta = info(sub / "complete.json")
        times.append(dict(task=t, seconds=meta["seconds"], panels=len(meta["panels"])))
        for name in (
            "scores",
            "metrics",
            "blocks",
            "levels",
            "events_seed",
            "rank_parts",
        ):
            if not meta["panels"] and name != "scores":
                assert seg and not seg.ranked
                continue
            frames[name].append(
                pd.read_csv(sub / (name + ".csv"), float_precision="round_trip")
            )
    df = {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}
    # The shared reader calls both full seven-column schemas "new".
    # Source here denotes acquisition in this study.
    df["scores"].loc[df["scores"].arm.isin(archived), "source"] = "archived"
    assert (
        len(df["blocks"]) == 93
        and len(df["metrics"]) == 93 * len(cells)
        and len(df["scores"]) == sum(72 + (29 if getattr(c, "generic_parent", False) else 0) for c in cells)
    )
    assert df["scores"].model.nunique() == n_models
    cal = []
    for c in cells:
        h = hold(c)
        h["arm"] = h.pop("objective")
        h.pop("representation")
        cal.append(h)
    put(tables / "normal.csv", cal)
    put(tables / "cpu_seconds.csv", times)
    for k, f in df.items():
        f.to_csv(tables / (k + ".csv"), index=False)
    from ..fusion_normal import SK

    (tables / "segments.csv").write_bytes((SK / "segments.csv").read_bytes())
    rows = []
    for (domain, panel), g in df["blocks"].groupby(["domain", "panel"]):
        files = defaultdict(list)
        for r in g.itertuples():
            with np.load(cache / r.task / "resample.npz") as stored:
                x = stored[panel]
                assert x.shape == (2001, 3, len(arms))
                files[r.file].append(x)
        assert len(files) == {"SKAB": 33, "SMD": 28}.get(domain, 1)
        v = np.mean([np.mean(s, axis=0) for s in files.values()], axis=0)
        stats = {a: v[:, :, j] for j, a in enumerate(arms)}
        stats.update({a + "-" + b: stats[a] - stats[b] for a, b in pairs})
        if interaction:
            stats["I"] = stats["O-G-O-N"] - stats["M-G-M-N"]
        for name, draws in stats.items():
            for j, seed in enumerate([*SEEDS, "mean"]):
                series = draws[:, j] if j < 3 else draws.mean(1)
                lo, hi = (
                    (np.nan, np.nan)
                    if g["sparse"].all()
                    else np.quantile(series[1:], [0.025, 0.975])
                )
                rows.append(
                    dict(
                        domain=domain,
                        panel=panel,
                        statistic=name,
                        seed=seed,
                        AP=series[0],
                        lo=lo,
                        hi=hi,
                        files=len(files),
                        segments=len(g),
                        fixed_segments=g["sparse"].sum(),
                    )
                )
    put(tables / "ap_intervals.csv", rows)
    ref = ARCHIVE / "time_generic_attribution" / "metrics.csv"
    prev = pd.read_csv(ref, float_precision="round_trip")
    prev = prev.loc[prev.representation.eq("Time")].rename(columns={"objective": "arm"})
    assert len(prev) == 93 * 6
    keys = ["domain", "panel", "file", "task", "lo", "hi", "n", "positives"]
    assert set(map(tuple, prev[keys].values)) == set(
        map(tuple, df["metrics"][keys].values)
    )
    prev[keys + ["seed", "arm", *old.METS]].assign(archive_sha=digest(ref)).to_csv(
        tables / "references.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--collect", action="store_true")
    a = parser.parse_args()
    if a.collect:
        collect()
    else:
        queue(a.workers)
