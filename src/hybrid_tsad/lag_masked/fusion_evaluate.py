"""Construct immutable aligned scores before post-hoc label joins."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve

from ..native_fraction.measure import labels
from .data import digest, tasks
from .external_common_axis import subset_metrics
from .fusion_normal import BASE, OLD, OUT, RAW, REP, SK, cpath
from .fusion_score import calibrated


def read(path):
    return json.loads(path.read_text())


def archived(task, stage, panel, a, b):
    base = (
        REP / "banks/2025"
        if stage != "Z" and task.startswith("machine")
        else BASE / "banks"
    )
    root = base / "C" / task / stage
    rec = read(root / "receipt.json")
    assert (
        rec["input"]["panels"][panel] == [a, b]
        and digest(root / "scores.npz") == rec["bank"]
    )
    if stage != "Z":
        assert digest(cpath(task if stage == "U" else "", stage)) == rec["parent"]
    return np.load(root / "scores.npz")[stage + "_" + panel]


def bank(task, stage, panel, a, b, target=False, clock=False):
    def fetch(arm, year=2025, state="Z"):
        base = OLD / "banks" / arm / str(year) / state
        m = read(base / (task + ".json"))
        path = base / (task + ".npz")
        assert digest(path) == m["bank"] and m["panels"][panel] == [a, b]
        return np.load(path)["scores"][a - m["start"] : b - m["start"], int(target)]

    def new(tag):
        meta = read(OUT / tag / (task + ".json"))
        path = OUT / tag / (task + ".npz")
        assert digest(path) == meta["sha"]
        return np.load(path)["v"][a - meta["start"] : b - meta["start"]]

    ols = new("OLS")
    d = dict(C=archived(task, stage, panel, a, b), R=ols[:, 0])
    if clock:
        v = new("Time")[:, int(target)]
        return dict(**d, Time=v[:, 0], Time_a2=v[:, -1])
    if stage == "Z":
        base = fetch("C")
        np.testing.assert_allclose(base[:, 0], d["C"], rtol=2e-5, atol=2e-5)
        d.update(
            abs=base[:, 1],
            C_a2=base[:, -1],
            C26=fetch("C", 2026)[:, 0],
            C27=fetch("C", 2027)[:, 0],
            OLS=ols[:, 1],
            OLS_a2=ols[:, 2 + int(target)],
        )
    for tag in ("B1", "B2"):
        x = fetch(tag, state=stage if tag == "B2" else "Z")
        d[tag] = x[:, 0]
        d[tag + "_a2"] = x[:, -1]
    return d


def reference(task, target, stage, clock=False):
    rx = "ref_time" if clock else "ref"
    ref = dict(np.load(OUT / rx / ((task if target else "source") + ".npz")))
    if stage != "Z":
        adapted = dict(
            np.load(OUT / rx / (stage + (task if stage == "U" else "") + ".npz"))
        )
        np.testing.assert_array_equal(adapted["ends"], ref["ends"])
        ref.update(adapted)
    if clock:
        c = dict(np.load(OUT / "ref" / ((task if target else "source") + ".npz")))
        np.testing.assert_array_equal(c["ends"], ref["ends"])
        ref.update(c)
    return ref


def events(y):
    change = np.diff(np.r_[0, np.array(y, int), 0])
    return list(zip(np.where(change == 1)[0], np.where(change == -1)[0]))


def assess(y, a, s, cuts, key, full=True):
    idx = np.arange(len(y))
    y = y > 0
    intervals = events(y)
    metrics = []
    event = []
    joint = []
    ranks = {}
    falses = {}
    for method, v in s.items():
        score = np.asarray(v, dtype=float)
        assert len(score) == len(y)
        m = subset_metrics(idx, score, y.astype(int), 0, len(y))
        fp, tp, _ = roc_curve(y, score, drop_intermediate=False)
        hit = score > cuts[method]
        normal = score[~y]
        r = rankdata(score, method="average")[y] - rankdata(score[y], method="average")
        rr = np.zeros(len(y))
        rr[y] = r / len(normal)
        assert abs(rr[y].mean() - m["ROC_AUC"]) < 1e-9
        rows = [rr[i:j].mean() for i, j in intervals]
        ranks[method] = np.asarray(rows)
        falses[method] = hit[~y]
        metrics.append(
            dict(
                **key,
                method=method,
                **m,
                tpr5=np.interp(0.05, fp, tp),
                fpr=hit[~y].mean(),
                tpr=hit[y].mean(),
                cut=cuts[method],
                events=len(intervals),
                event_rank=np.mean(rows),
            )
        )
        if full:
            med = np.median([j - i for i, j in intervals])
            for (i, j), rank in zip(intervals, rows):
                event.append(
                    dict(
                        **key,
                        method=method,
                        start=a + i,
                        end=a + j,
                        length=j - i,
                        duration="short" if j - i <= med else "long",
                        rank=rank,
                        hit=hit[i:j].mean(),
                    )
                )
    if full:
        for i, t in enumerate(s):
            for u in list(s)[i + 1 :]:
                x, z = ranks[t], ranks[u]
                xt = x <= np.quantile(x, 0.25)
                zt = z <= np.quantile(z, 0.25)
                ft, fu = falses[t], falses[u]
                union = (ft | fu).sum()
                joint.append(
                    dict(
                        **key,
                        left=t,
                        right=u,
                        rho=np.corrcoef(rankdata(x), rankdata(z))[0, 1]
                        if np.ptp(x) * np.ptp(z) > 0
                        else np.nan,
                        weak_left=xt.sum(),
                        weak_right=zt.sum(),
                        gain_right=(z - x)[xt].mean(),
                        gain_left=(x - z)[zt].mean(),
                        both=int((ft & fu).sum()),
                        either=int(union),
                        jaccard=(ft & fu).sum() / union if union else np.nan,
                    )
                )
    return metrics, event, joint


def process(args):
    task, stage, clock = args
    root = OUT / ("time_eval" if clock else "eval") / (task + stage)
    if (root / "done").exists():
        return
    root.mkdir(exist_ok=True, parents=True)
    sk = task.startswith("sk_")
    if sk:
        j = int(task[3:])
        record = pd.read_csv(SK / "segments.csv").iloc[j]
        panels = {"public": [int(record.start + 191), int(record.stop)]}
    else:
        panels = read(OLD / "banks/C/2025/Z" / (task + ".json"))["panels"]
    rows = [[], [], [], []]
    for panel, (a, b) in panels.items():
        if stage != "Z" and panel != "query":
            continue
        for target in [False, True] if stage == "Z" else [False]:
            permission = "target" if target else "source"
            if sk:
                data = dict(np.load(OUT / "sk" / f"{j}.npz"))
                if clock:
                    data.update(dict(np.load(OUT / "sk_time" / f"{j}.npz")))
                if target:
                    data.update(
                        {
                            k.replace("_target", "_a2"): v
                            for k, v in data.items()
                            if k.endswith("_target")
                        }
                    )
                file = record.file
            else:
                data = bank(task, stage, panel, a, b, target, clock)
                file = task
            ref = reference("SKAB" if sk else task, target, stage, clock)
            tags = (
                ("Time",)
                if clock
                else (("B1", "OLS", "B2") if stage == "Z" else ("B1", "B2"))
            )
            s, cuts, g = calibrated(ref, data, tags, stage == "Z" and not clock)
            if clock:
                del s["C"]
            key = dict(
                task=task,
                file=file,
                domain="SKAB"
                if sk
                else ("SMD" if task.startswith("machine") else task),
                stage=stage,
                panel=panel,
                permission=permission,
            )
            if not sk or record.ranked:
                # All choices, transformations and thresholds fixed before joining annotations.
                y = (
                    pd.read_csv(RAW / file, sep=";").anomaly.values[a:b]
                    if sk
                    else labels(task)[a:b]
                )
                for r, table in zip(rows, assess(y, a, s, cuts, key, not clock)):
                    r.extend(table)
            for tag, w in g.items():
                rows[3].append(
                    dict(
                        **key,
                        branch=tag,
                        nfit=int(ref["n"]),
                        ncut=len(ref["ends"]) - int(ref["n"]),
                        R=data["R"].mean(),
                        g=w.mean(),
                        g95=np.quantile(w, 0.95),
                    )
                )
    for tab, name in zip(rows, ["metrics", "events", "overlap", "gates"]):
        if tab:
            pd.DataFrame(tab).to_csv(root / (name + ".csv"), index=False)
    (root / "done").touch()
    print(task, stage, clock, flush=True)


def run(mode):
    clock = mode == "time"
    jobs = []
    for q in tasks():
        for stage in ["Z"] if clock else ["Z", "S", "U"]:
            if mode == "ready" and (
                not (OUT / "OLS" / (q + ".json")).exists()
                or not (OUT / "ref" / (q + ".npz")).exists()
                or not (OUT / "ref" / ("U" + q + ".npz")).exists()
            ):
                continue
            jobs.append((q, stage, clock))
    for r in pd.read_csv(SK / "segments.csv").itertuples():
        if r.scored and (mode != "ready" or (OUT / "sk" / f"{r.segment}.npz").exists()):
            jobs.append(("sk_" + str(r.segment), "Z", clock))
    with ProcessPoolExecutor(10) as pool:
        list(pool.map(process, jobs))


if __name__ == "__main__":
    run(sys.argv[1])
