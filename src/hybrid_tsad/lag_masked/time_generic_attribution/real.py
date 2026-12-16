"""Post-seal evaluation. No metric or event information enters the scorers."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from ..fusion_evaluate import labels, RAW, events
from ..external_common_axis import subset_metrics
from ..conditional_validity.real import ranks
from ..reference_excess.uncertainty import full_draws
from ..time_adapt_evaluate import parts
from .banks import ARCHIVE, get, hold, key, jobs
from .design import ROOT, SEEDS, cells, Cell, put
from .contrasts import ORDER

CACHE = ROOT / "posthoc"
METS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr"]
AXIS = ["domain", "panel", "file", "task"]


@lru_cache(None)
def reference():
    # Only frozen baseline scores. No reuse of a row from another time panel.
    tg = pd.read_csv(
        ARCHIVE / "relation_evidence/reference_excess/tables/complete.csv",
        float_precision="round_trip",
    )
    fr = pd.read_csv(
        ARCHIVE / "correspondence/repeat/metrics.csv", float_precision="round_trip"
    )
    rows = {}
    for r in tg[tg.method.eq("Time")].itertuples():
        rows["Time", "Generic", r.seed, r.task, r.panel] = r
    for r in fr[
        fr.method.eq("official") & fr.tag.isin(["BaseS", "GenericS"])
    ].itertuples():
        rows["FrFT", r.tag[:-1], r.seed, r.task, r.panel] = r
    assert len(rows) == 3 * 93 + 6 * 65
    return rows


@lru_cache(None)
def threshold(c):
    return hold(c)["threshold"]


def describe(y, start, raw, cut, metadata, prev):
    """Return ranked identities and diagnostics for one unchanged record."""
    x = raw[:, 0]
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    assert np.isfinite(raw).all() and len(y) == len(x)
    assert len(pos) > 0 and len(neg) > 0
    precision, percent, _ = ranks(x, pos, neg)
    fp, tp, _ = roc_curve(y, x, drop_intermediate=False)
    row = dict(
        **metadata,
        lo=start,
        hi=start + len(y),
        n=len(y),
        positives=len(pos),
        cut=cut,
        AP=precision.mean(),
        ROC_AUC=percent.mean(),
        tpr5=np.interp(0.05, fp, tp),
        fpr=(x[~y] > cut).mean(),
        tpr=(x[y] > cut).mean(),
        metric_source="archived" if prev is not None else "new",
    )
    check = np.array([average_precision_score(y, x), roc_auc_score(y, x)])
    np.testing.assert_allclose(check, [row["AP"], row["ROC_AUC"]], atol=1e-10, rtol=0)
    if prev is not None:
        assert len(pos) == prev.positives and len(y) == prev.points
        for k in ("AP", "ROC_AUC", "tpr5", "fpr", "tpr"):
            np.testing.assert_allclose(row[k], getattr(prev, k), rtol=0, atol=1e-9)
        np.testing.assert_allclose(cut, prev.cut, rtol=2e-5, atol=2e-5)
        row.update({k: getattr(prev, k) for k in METS})
    else:
        m = subset_metrics(np.arange(len(y)), x, y.astype(int), 0, len(y))
        np.testing.assert_allclose(check, [m["AP"], m["ROC_AUC"]], rtol=0, atol=1e-10)
        row.update({k: m[k] for k in METS[:4]})
    extra = metadata["panel"] == "query" and metadata["representation"] == "Time"
    if extra:
        assert raw.shape[1] == 7
    # Do not treat a difference in the order of averaging and absolute values as cosine.
    own, joint = raw[:, 1], raw[:, 2]
    direct = raw[:, 5] if extra else None
    ownp, ownr, _ = ranks(own, pos, neg)
    jointp, jointr, _ = ranks(joint, pos, neg)
    v = np.full(len(pos), np.nan) if direct is None else ranks(direct, pos, neg)[0]
    rnormal, revent = parts(own, joint, y)
    np.testing.assert_allclose((rnormal + revent)[y], jointr - ownr, rtol=0, atol=1e-12)
    row.update(
        own_AP=ownp.mean(),
        joint_AP=jointp.mean(),
        read_AP=jointp.mean() - ownp.mean(),
        own_auc=ownr.mean(),
        joint_auc=jointr.mean(),
        read_auc=jointr.mean() - ownr.mean(),
        direct_AP=v.mean(),
        cosine_gap=precision.mean() - v.mean(),
        order_gap=v.mean() - jointp.mean(),
        own_event=own[y].mean(),
        joint_event=joint[y].mean(),
        own_negative=own[~y].mean(),
        joint_negative=joint[~y].mean(),
    )
    pts = dict(
        rank=percent,
        precision=precision,
        hit=x[y] > cut,
        own_rank=ownr,
        joint_rank=jointr,
        read_event_side=revent[y],
        read_normal_side=rnormal[y],
        own_precision=ownp,
        joint_precision=jointp,
        direct_precision=v,
    )
    return row, pts


def sides(x, y, clean, group, start, stop):
    # 'negative' includes recovery points, 'clean' requires the whole 192.
    sel = {"negative": ~y, "clean": clean, "event": y}[group]
    cols = ["official", "own", "joint", "own_mse", "joint_mse", "direct", "cosine"]
    a = x[sel]
    levels = {
        k: (a[:, i].mean() if len(a) and i < a.shape[1] else np.nan)
        for i, k in enumerate(cols)
    }
    if levels["own_mse"] == levels["own_mse"]:
        levels["gain_mse"] = levels["own_mse"] - levels["joint_mse"]
    else:
        levels["gain_mse"] = np.nan
    levels.update(group=group, count=len(a), lo=start, hi=stop)
    return levels


def footprint(positive, start, stop):
    ends = np.arange(start, stop)
    assert start >= 191 and stop <= len(positive)
    cs = np.r_[0, positive.cumsum()]
    return cs[ends + 1] == cs[ends - 191]


def panel_eval(task, file, panel, raws, positive, start, stop, out):
    dom = (
        "SKAB"
        if task.startswith("sk_")
        else ("SMD" if task.startswith("machine-") else task)
    )
    ids = dict(domain=dom, panel=panel, file=file, task=task)
    y = positive[start:stop]
    clean = footprint(positive, start, stop)
    slices = events(y)
    pos = np.flatnonzero(y)
    spans = [slice(*np.searchsorted(pos, [a, b])) for a, b in slices]
    values = []
    keys = []
    for seed in SEEDS:
        for rep, obj in ORDER:
            cell = Cell("real", rep, seed, obj)
            meta = dict(**ids, **key(cell))
            raw = raws[cell][panel]
            assert len(raw) == len(y)
            prev = reference().get((rep, obj, seed, task, panel))
            assert (prev is None) == (
                cell.new or (rep == "FrFT" and panel == "query" and dom == "SMD")
            )
            scores, p = describe(y, start, raw, threshold(cell), meta, prev)
            values.append(raw[:, 0])
            keys.append((seed, rep, obj))
            if panel == "query" and rep == "Time":
                for group in ["negative", "clean", "event"]:
                    out["levels"].append(
                        {**meta, **sides(raw, y, clean, group, start, stop)}
                    )
            # Switch the event and negative distributions separately at identical timestamps.
            if obj == "Generic":
                ref = raws[cell.with_objective("Base")][panel][:, 0]
                background, event = parts(ref, raw[:, 0], y)
                bg, ev = background[y], event[y]
            else:
                bg = ev = np.zeros(len(pos))
            harm = []
            for (i, j), idx in zip(slices, spans, strict=True):
                event_score = raw[i:j].mean(0)
                r = {k: v[idx].mean() for k, v in p.items()}
                read = r["joint_rank"] - r["own_rank"]
                r.update(
                    **meta,
                    start=start + i,
                    stop=start + j,
                    length=j - i,
                    value=event_score[0],
                    own_mae=event_score[1],
                    joint_mae=event_score[2],
                    own_mse=event_score[3]
                    if len(event_score) == 7 and rep == "Time" and panel == "query"
                    else np.nan,
                    joint_mse=event_score[4]
                    if len(event_score) == 7 and rep == "Time" and panel == "query"
                    else np.nan,
                    direct=event_score[5]
                    if len(event_score) == 7 and rep == "Time" and panel == "query"
                    else np.nan,
                    cosine=event_score[6]
                    if len(event_score) == 7 and rep == "Time" and panel == "query"
                    else np.nan,
                    read_rank=read,
                    normal_side=bg[idx].mean(),
                    event_side=ev[idx].mean(),
                    ap_part=p["precision"][idx].sum() / len(pos),
                    read_part=(
                        p["joint_precision"][idx] - p["own_precision"][idx]
                    ).sum()
                    / len(pos),
                )
                out["events_seed"].append(r)
                harm.append(read < 0)
            scores.update(
                events=len(slices),
                read_harmed=sum(harm),
                event_rank=np.mean([p["rank"][idx].mean() for idx in spans]),
                score_negative=raw[~y, 0].mean(),
                score_event=raw[y, 0].mean(),
            )
            out["metrics"].append(scores)
    # Same event/1536-point normal block weights for every model and seed.
    a, k, b, sparse = full_draws(y, start, task, panel, values)
    assert k == len(slices)
    np.testing.assert_allclose(
        a[0], [z["AP"] for z in out["metrics"][-len(keys) :]], rtol=0, atol=1e-10
    )
    assert keys == [(seed, rep, obj) for seed in SEEDS for rep, obj in ORDER]
    out["blocks"].append(dict(**ids, events=k, negative_blocks=b, sparse=sparse))
    return a.reshape(len(a), 3, 4)


def evaluate(task):
    begin = time.monotonic()
    _, ref, seg = next(j for j in jobs() if j[0] == task)
    file = seg.file if seg else task
    positive = (
        pd.read_csv(RAW / file, sep=";").anomaly.to_numpy() if seg else labels(task)
    ) > 0
    raws = {c: get(c, task, ref, True)[0] for c in cells("real")}
    assert all(list(v) == list(next(iter(raws.values()))) for v in raws.values())
    out = defaultdict(list)
    arrays = {}
    tmp = CACHE / task
    tmp.mkdir(parents=True, exist_ok=True)
    if seg is None or seg.ranked:
        for panel in next(iter(raws.values())):
            a, b = ref["panels"][panel]
            arrays[panel] = panel_eval(task, file, panel, raws, positive, a, b, out)
        np.savez_compressed(tmp / "resample.npz", **arrays)
        for name, rows in out.items():
            put(tmp / (name + ".csv"), rows)
    else:
        a, b = ref["panels"]["public"]
        assert np.unique(positive[a:b]).size == 1
    duration = round(time.monotonic() - begin, 3)
    (tmp / "complete.json").write_text(
        json.dumps(dict(seconds=duration, panels=list(arrays))), encoding="utf8"
    )
    return task, duration


def ready(task):
    n = 6 if task == "SWAT" else 1
    for seed in SEEDS:
        c = Cell("real", "Time", seed, "Base")
        p = c.work / "banks" / c.tag
        if not c.endpoint.with_name("done.json").exists():
            return False
        if not (c.work / "holdout/BaseS.json").exists():
            return False
        if n == 1:
            if not (p / f"{task}.json").is_file():
                return False
        elif not all((p / f"{task}_{i}of6.json").exists() for i in range(n)):
            return False
    return True


def queue(workers):
    todo = [
        task for task, _, _ in jobs() if not (CACHE / task / "complete.json").exists()
    ]
    active = {}
    with ProcessPoolExecutor(workers) as pool:
        while todo or active:
            for task, job in list(active.items()):
                if job.done():
                    print(job.result(), flush=True)
                    del active[task]
            for task in todo.copy():
                if len(active) >= workers:
                    break
                if not ready(task):
                    continue
                active[task] = pool.submit(evaluate, task)
                todo.remove(task)
            if active or todo:
                errors = [
                    f
                    for f in (ROOT / "logs").glob("score*.status")
                    if f.read_text().strip() != "0"
                ]
                if errors:
                    raise RuntimeError(f"Inspect {errors}")
                time.sleep(3)
    print("All 67 sealed records processed.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default=5, type=int)
    ap.add_argument("--task")
    a = ap.parse_args()
    if a.task:
        print(evaluate(a.task))
    else:
        queue(a.workers)
