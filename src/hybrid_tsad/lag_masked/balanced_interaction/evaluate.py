"""Evaluate a task only after the nine official banks are sealed. No fitting here."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from time import monotonic, sleep
import numpy as np
import pandas as pd

from ..conditional_validity.real import ranks
from ..fusion_evaluate import RAW, events, labels
from ..time_adapt_evaluate import parts
from ..time_generic_attribution import real as old
from ..time_generic_attribution.banks import get, hold, jobs, paths
from ..time_generic_attribution.design import put, info, digest
from ..reference_excess.uncertainty import full_draws
from .design import SEEDS, ROOT, TABLES, ARMS, ARCHIVE
from .score import endpoints

CACHE = ROOT / "posthoc"
CELLS = list(endpoints("real"))
PAIR = (("Interaction", "Normal"), ("Interaction", "Pair"), ("Pair", "Normal"))
assert [(c.seed, c.arm) for c in CELLS] == [(s, a) for s in SEEDS for a in ARMS]


def panel_eval(
    task, file, panel, raws, positive, start, stop, out, cells=CELLS, pairs=PAIR
):
    domain = (
        "SKAB"
        if task.startswith("sk_")
        else "SMD"
        if task.startswith("machine-")
        else task
    )
    ids = dict(domain=domain, panel=panel, file=file, task=task)
    y = positive[start:stop]
    clean = old.footprint(positive, start, stop)
    slices = events(y)
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    spans = [slice(*np.searchsorted(pos, [a, b])) for a, b in slices]
    values = []
    markers = {}
    for c in cells:
        raw = raws[c][panel]
        cols = getattr(c, 'public_columns', 7) if panel == 'public' else 7
        assert raw.shape == (len(y), cols)
        # All new banks also contain per-view absolute and cosine terms on public.
        scores, p = old.describe(
            y,
            start,
            raw,
            old.threshold(c),
            dict(**ids, representation=c.rep, objective=c.arm, seed=c.seed),
            None,
        )
        if panel != "query" and cols == 7:
            direct = ranks(raw[:, 5], pos, neg)[0]
            p["direct_precision"] = direct
            scores.update(
                direct_AP=direct.mean(),
                cosine_gap=scores["AP"] - direct.mean(),
                order_gap=direct.mean() - scores["joint_AP"],
            )
        del scores["representation"], scores["objective"]
        scores["arm"] = c.arm
        v = (
            scores["own_AP"]
            + scores["read_AP"]
            + scores["order_gap"]
            + scores["cosine_gap"]
        )
        if cols == 7:
            np.testing.assert_allclose(v, scores["AP"], rtol=0, atol=1e-10)
        else:
            assert cols == 3 and not c.new and panel == "public"
            scores["metric_source"] = "archived bank"
        values.append(raw[:, 0])
        markers[c.seed, c.arm] = (raw[:, 0], p["rank"])
        meta = dict(**ids, seed=c.seed, arm=c.arm)
        for group in ["negative", "clean", "event"]:
            out["levels"].append(
                {**meta, **old.sides(raw, y, clean, group, start, stop)}
            )
        ev_rows = []
        for (i, j), idx in zip(slices, spans, strict=True):
            r = {k: a[idx].mean() for k, a in p.items()}
            vals = np.pad(raw[i:j].mean(0), (0, 7-cols), constant_values=np.nan)
            ev_rows.append(
                dict(
                    **meta,
                    start=start + i,
                    stop=start + j,
                    length=j - i,
                    **r,
                    read_rank=r["joint_rank"] - r["own_rank"],
                    value=vals[0],
                    own_mae=vals[1],
                    joint_mae=vals[2],
                    own_mse=vals[3],
                    joint_mse=vals[4],
                    direct=vals[5],
                    cosine=vals[6],
                    ap_part=p["precision"][idx].sum() / len(pos),
                    read_part=(
                        p["joint_precision"][idx] - p["own_precision"][idx]
                    ).sum()
                    / len(pos),
                )
            )
        out["events_seed"].extend(ev_rows)
        np.testing.assert_allclose(
            sum(r["ap_part"] for r in ev_rows), scores["AP"], atol=1e-10
        )
        scores.update(
            events=len(slices),
            read_harmed=sum(r["read_rank"] < 0 for r in ev_rows),
            event_rank=np.mean([r["rank"] for r in ev_rows]),
            score_negative=raw[~y, 0].mean(),
            score_event=raw[y, 0].mean(),
        )
        out["metrics"].append(scores)
    for seed in SEEDS:
        for arm, ref in pairs:
            x, before = markers[seed, ref]
            z, after = markers[seed, arm]
            normal, case = parts(x, z, y)
            np.testing.assert_allclose((normal + case)[y], after - before, atol=1e-12)
            for (i, j), idx in zip(slices, spans, strict=True):
                out["rank_parts"].append(
                    dict(
                        **ids,
                        start=start + i,
                        stop=start + j,
                        seed=seed,
                        comparison=arm + "-" + ref,
                        normal_side=normal[i:j].mean(),
                        event_side=case[i:j].mean(),
                    )
                )
    curves, k, b, sparse = full_draws(y, start, task, panel, values)
    assert k == len(slices)
    np.testing.assert_allclose(
        curves[0], [r["AP"] for r in out["metrics"][-len(cells) :]], atol=1e-10
    )
    out["blocks"].append(dict(**ids, events=k, negative_blocks=b, sparse=sparse))
    return curves.reshape(len(curves), len(SEEDS), len(cells) // len(SEEDS))


def evaluate(task):
    start = monotonic()
    _, ref, seg = next(q for q in jobs() if q[0] == task)
    file = seg.file if seg else task
    raws = {}
    out = defaultdict(list)
    for c in CELLS:
        for path in paths(c, task):
            assert info(path)["tag"] == c.tag
        raws[c], logs = get(c, task, ref, True)
        for r in logs:
            r.pop("representation")
            r["arm"] = r.pop("objective")
            out["scores"].append(r)
    assert all(list(r) == list(raws[CELLS[0]]) for r in raws.values())
    positive = (
        pd.read_csv(RAW / file, sep=";").anomaly.to_numpy() if seg else labels(task)
    ) > 0
    tmp = CACHE / task
    tmp.mkdir(parents=True, exist_ok=True)
    arrays = {}
    if seg is None or seg.ranked:
        for panel in raws[CELLS[0]]:
            a, b = ref["panels"][panel]
            arrays[panel] = panel_eval(task, file, panel, raws, positive, a, b, out)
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


def ready(task):
    for c in CELLS:
        if not (c.work / "holdout" / (c.tag + ".json")).exists():
            return False
        if task == "SWAT":
            if not all((c.banks / f"SWAT_{i}of6.json").exists() for i in range(6)):
                return False
        elif not (c.banks / (task + ".json")).exists():
            return False
    return True


def queue(workers):
    todo = [t for t, _, _ in jobs() if not (CACHE / t / "complete.json").exists()]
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
                if ready(task):
                    active[task] = pool.submit(evaluate, task)
                    todo.remove(task)
            if active or todo:
                sleep(6)
    collect()


def collect():
    frames = defaultdict(list)
    times = []
    for t, _, seg in jobs():
        sub = CACHE / t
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
    assert (
        len(df["blocks"]) == 93
        and len(df["metrics"]) == 93 * 9
        and len(df["scores"]) == 72 * 9
    )
    assert df["scores"].model.nunique() == 9
    cal = []
    for c in CELLS:
        h = hold(c)
        h["arm"] = h.pop("objective")
        h.pop("representation")
        cal.append(h)
    put(TABLES / "normal.csv", cal)
    put(TABLES / "cpu_seconds.csv", times)
    for k, f in df.items():
        f.to_csv(TABLES / (k + ".csv"), index=False)
    from ..fusion_normal import SK

    (TABLES / "segments.csv").write_bytes((SK / "segments.csv").read_bytes())
    rows = []
    for (domain, panel), g in df["blocks"].groupby(["domain", "panel"]):
        files = defaultdict(list)
        for r in g.itertuples():
            with np.load(CACHE / r.task / "resample.npz") as stored:
                x = stored[panel]
                assert x.shape == (2001, 3, 3)
                files[r.file].append(x)
        assert len(files) == {"SKAB": 33, "SMD": 28}.get(domain, 1)
        v = np.mean([np.mean(s, axis=0) for s in files.values()], axis=0)
        stats = {a: v[:, :, j] for j, a in enumerate(ARMS)}
        stats.update({a + "-" + b: stats[a] - stats[b] for a, b in PAIR})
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
    put(TABLES / "ap_intervals.csv", rows)
    ref = ARCHIVE / "time_generic_attribution" / "metrics.csv"
    prev = pd.read_csv(ref, float_precision="round_trip")
    prev = prev.loc[prev.representation.eq("Time")].rename(columns={"objective": "arm"})
    assert len(prev) == 93 * 6
    keys = ["domain", "panel", "file", "task", "lo", "hi", "n", "positives"]
    assert set(map(tuple, prev[keys].values)) == set(
        map(tuple, df["metrics"][keys].values)
    )
    prev[keys + ["seed", "arm", *old.METS]].assign(archive_sha=digest(ref)).to_csv(
        TABLES / "references.csv", index=False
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
