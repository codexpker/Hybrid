"""Post-seal label join and per-record paired statistics. No model imports in workers beyond shared utilities."""

import multiprocessing as mp
import os
import time
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_curve, roc_auc_score
from ..conditional_local_events.score import entries, digest, write
from ..conditional_response.report import block_ap
from ..tf_sender.events import contributions
from ..lag_masked.fusion_evaluate import RAW, events, labels, subset_metrics
from .model import ROOT, CFG, read, parent
from .scores import TF, MAIN, PAPER
from .stats import save, rates, interval, contrasts

DOC = Path(
    os.getenv(
        "ATTR_DOC", "docs/experiments/lag_masked/range_restoration/innovation_read"
    )
)
DN = "DN-Read"
HISTORY = [DN, "Time-Generic"]
DOMAIN = ["SMD", "SKAB", "PSM", "SWAT"]


def historical(name):
    df = pd.read_csv(DOC / "preserved_own_read" / (name + ".csv"))
    return df[
        (df.panel == "public") & (df.seed == 2025) & df.arm.isin(["DN-Read", "G-M0"])
    ].replace({"arm": {"G-M0": "Time-Generic"}})


def old_scores(task, a, b):
    p = (
        ROOT.parent
        / "lag_masked_preserved_own_read_v1/public/2025/DN-Read/banks/real_2025_DN-Read"
    )
    files = [task] if task != "SWAT" else [f"SWAT_{j}of6" for j in range(6)]
    result = []
    start = a
    for k in files:
        meta = read(p / (k + ".json"))
        f = p / (k + ".npz")
        assert meta["model"] == CFG["dn"] and meta["sha"] == digest(f)
        assert meta["panels"]["public"] == [a, b] and meta["start"] == start
        assert meta["fields"][:2] == ["official", "own"]
        result.append(np.load(f)["values"][:, :2])
        start = meta["stop"]
    return np.concatenate(result)[: b - a]


def data():
    doc = read(ROOT / "seal.json")
    assert read(ROOT / "verified.json")["seal"] == digest(ROOT / "seal.json")
    assert doc["stamp"] == digest(ROOT / "frozen.json")
    cols = doc["columns"]
    tasks = {}
    check = []
    for task, _, panels, file in entries("Z"):
        a, b = panels["public"]
        path = ROOT / "scores" / (task + ".npy")
        assert doc["tasks"][task]["sha"] == digest(path)
        d = (
            "SKAB"
            if task.startswith("sk_")
            else ("SMD" if task.startswith("machine-") else task)
        )
        if d != "SKAB":
            file = task
        y = (
            pd.read_csv(RAW / file, sep=";").anomaly.to_numpy()
            if d == "SKAB"
            else labels(task)
        )[a:b] > 0
        z = np.load(path).T.copy()
        assert len(y) == z.shape[1] == b - a
        s = dict(zip(cols, z))
        old = old_scores(task, a, b)
        s[DN], s["DN-own"] = old.T
        s["P"] = np.load(parent.P / "Z" / (task + ".npy"))
        partial = s["incomplete"] > 0
        err = abs(s["oldOwn"] - s["DN-own"])
        valid = np.unique(y).size == 2
        check.append(
            dict(
                domain=d,
                file=file,
                task=task,
                start=a,
                end=b,
                n=len(y),
                included=valid,
                complete=(~partial).sum(),
                incomplete=partial.sum(),
                tiny=int(s["small"].sum()),
                own_max=err.max(),
                own_mean=err.mean(),
                own_complete_max=err[~partial].max(initial=0),
                **{k: v.max() for k, v in s.items() if k.startswith("small_")},
            )
        )
        if valid:
            tasks[task] = (d, file, a, y, s)
        else:
            assert d == "SKAB"
    assert len(check) == 67 and len(tasks) == 64
    save("panels", check)
    return (
        tasks,
        cols[: cols.index("prototype4")] + ["P", DN],
        cols[cols.index("prototype4") : cols.index("incomplete")] + ["DN-own"],
    )


def masks():
    by = {}
    result = {}
    for key, (d, f, a, y, s) in TASKS.items():
        by.setdefault((d, f), []).append(key)
    for keys in by.values():
        y = np.concatenate([TASKS[k][3] for k in keys])
        t = np.concatenate([TASKS[k][4][TF] for k in keys])
        top = np.flatnonzero(~y)
        chosen = top[
            np.argsort(-t[top], kind="stable")[: int(np.ceil(len(top) * 0.05))]
        ]
        flag = np.zeros_like(y)
        flag[chosen] = True
        start = 0
        for k in keys:
            end = start + len(TASKS[k][3])
            result[k] = flag[start:end]
            start = end
    return result


def compute(m):
    rows = []
    event = []
    ranks = []
    swat = []
    for task, (d, f, a, y, scores) in TASKS.items():
        s = scores[m].astype(float)
        common = dict(model=m, domain=d, file=f, task=task)
        if m not in MODELS:
            rows.append(
                dict(
                    **common,
                    AP=average_precision_score(y, s),
                    ROC_AUC=roc_auc_score(y, s),
                    positive=s[y].mean(),
                    normal=s[~y].mean(),
                )
            )
            continue
        r = subset_metrics(np.arange(len(s)), s, y.astype(int), 0, len(s))
        fp, tp, _ = roc_curve(y, s)
        rows.append(
            dict(
                **common,
                **r,
                tpr5=np.interp(0.05, fp, tp),
                **rates(s[~y], s[y], TH.get(m)),
            )
        )
        rank = rankdata(s) / len(y)
        parts = contributions(y, s)
        onset = np.zeros_like(y)
        others = []
        for i, j in events(y):
            boundary = min(j, i + 32)
            late = min(j, i + 191)
            onset[i:boundary] = True
            on = rank[i:boundary].mean()
            n = j - i
            event.append(
                dict(
                    **common,
                    start=a + i,
                    end=a + j,
                    length=n,
                    rank=rank[i:j].mean(),
                    onset=on,
                    ap=parts[i:j].sum(),
                    early=parts[i:boundary].sum(),
                    mid=parts[boundary:late].sum(),
                    late=parts[late:j].sum(),
                )
            )
            if task == "SWAT":
                if a + i != 722828:
                    others.append(on)
                else:
                    assert a + j == 758728 and not y[j : j + 192].any()
                    keep = np.ones(len(s), bool)
                    keep[i:j] = False
                    swat.append(
                        dict(
                            model=m,
                            AP=r["AP"],
                            AP_without=average_precision_score(y[keep], s[keep]),
                            whole=rank[i:j].mean(),
                            onset=on,
                            sustained=rank[i + 32 : j].mean(),
                            prefix=rank[i + 32 : i + 191].mean(),
                            full=rank[i + 191 : j].mean(),
                            recovery=rank[j : j + 192].mean(),
                        )
                    )
        if task == "SWAT":
            assert len(others) == 34
            swat[-1]["other_onsets"] = np.mean(others)
        for phase, v in [
            ("normal", ~y),
            ("top", TOP[task]),
            ("fault", y),
            ("onset", onset),
            ("sustain", y & ~onset),
        ]:
            if v.any():
                ranks.append(
                    dict(
                        **common,
                        phase=phase,
                        count=v.sum(),
                        score=s[v].sum(),
                        rank=rank[v].sum(),
                        down=(s[v] < scores[TF][v] - 3e-6).sum(),
                        up=(s[v] > scores[TF][v] + 3e-6).sum(),
                    )
                )
    print(m, flush=True)
    return rows, event, ranks, swat


def draws(m):
    out = {}
    for d in ("PSM", "SWAT"):
        _, _, _, y, s = TASKS[d]
        out[d] = block_ap(y, s[m], W[d])
    return out


def merge(values):
    return pd.DataFrame([r for v in values for r in v])


def macro(df, cols):
    files = df.groupby(["domain", "model", "file"])[cols].mean()
    return files.reset_index(), files.groupby(["domain", "model"]).mean().reset_index()


def tables(results):
    records, ev, profiles, sw = map(merge, zip(*results))
    metrics = records[records.model.isin(MODELS)].drop(columns=["positive", "normal"])
    save("records", metrics)
    save("swat", sw)
    save(
        "diagnostics",
        macro(
            records[~records.model.isin(MODELS)],
            ["AP", "ROC_AUC", "positive", "normal"],
        )[1],
    )
    cols = [
        "AP",
        "ROC_AUC",
        "VUS_PR",
        "VUS_ROC",
        "tpr5",
        "fpr5",
        "tpr_at",
        "source_fpr",
        "source_tpr",
    ]
    units, overall = macro(metrics, cols)
    old = historical("by_file").rename(columns={"arm": "model"})
    g = old[old.model == "Time-Generic"]
    units = pd.concat(
        [units, g[["domain", "model", "file", *cols[:5]]]], ignore_index=True
    )
    save("units", units)
    save(
        "metrics",
        pd.concat(
            [overall, g.groupby(["domain", "model"], as_index=False)[cols[:5]].mean()]
        ),
    )
    tab = units.pivot(index=["domain", "file"], columns="model", values="AP")
    assert not tab.isna().any().any()
    for k in (TF, "T0.Res4", "AR16.ResMS", "A-MS.ResMS", DN):
        tab["delta_" + k] = tab[MAIN] - tab[k]
    save("unit_ap", tab.reset_index())
    group = ["domain", "model", "phase"]
    by = profiles.groupby(group + ["file"])[
        ["score", "rank", "up", "down", "count"]
    ].sum()
    for col in ["score", "rank", "up", "down"]:
        by[col] /= by["count"]
    save("profiles", by.groupby(group).mean().reset_index())
    # The unit-average of segment averages is applied exactly once to each positive.
    per = metrics[metrics.model == TF]
    weights = per.groupby(["domain", "file"]).size()
    counts = per.groupby("domain").file.nunique()
    ev["weight"] = [1 / (weights[d, f] * counts[d]) for d, f in zip(ev.domain, ev.file)]
    event_keys = ["domain", "file", "task", "start", "end", "length"]
    ev["bucket"] = pd.cut(
        ev.length, [0, 32, 191, np.inf], labels=["short", "medium", "long"]
    )
    assert ev.groupby("model").size().eq(462).all()
    for col in ("ap", "early", "mid", "late"):
        ev[col] *= ev.weight
    group = ["domain", "model"]
    v = ev.groupby(group, observed=True)[["ap", "early", "mid", "late"]].sum()
    np.testing.assert_allclose(v.ap, v.early + v.mid + v.late, atol=1e-12)
    np.testing.assert_allclose(
        v.ap, overall.set_index(group).sort_index().AP, atol=1e-12
    )
    save(
        "length_phase",
        ev.groupby(group + ["bucket"], observed=True, as_index=False).agg(
            events=("ap", "size"),
            ap=("ap", "sum"),
            early=("early", "sum"),
            mid=("mid", "sum"),
            late=("late", "sum"),
            rank=("rank", "mean"),
            onset=("onset", "mean"),
        ),
    )
    wide = ev[ev.model.isin([*PAPER, DN, "P"])].pivot(
        index=event_keys,
        columns="model",
        values=["ap", "onset", "rank", "early", "mid", "late"],
    )
    wide.columns = ["_".join(c) for c in wide.columns]
    for c in ["ap", "onset", "rank", "early", "mid", "late"]:
        wide["delta_" + c] = wide[c + "_" + MAIN] - wide[c + "_" + TF]
    save("events", wide.reset_index())
    archive = (
        historical("events_seed")
        .query("arm=='DN-Read'")
        .rename(columns={"stop": "end"})
        .set_index(event_keys)
    )
    check = ev[ev.model == DN].set_index(event_keys)
    assert len(archive) == 462 and check.index.sort_values().equals(
        archive.index.sort_values()
    )
    ref = archive.ap_part.loc[check.index]
    print("archive check", ref.groupby(level=0).sum(), check.ap.groupby(level=0).sum())
    if np.max(abs(ref - check.ap)) > 1e-9:
        np.testing.assert_allclose(ref * check.weight, check.ap, atol=1e-9)
    z = overall.set_index(group)
    ref = historical("by_seed").query("arm=='DN-Read'").set_index("domain")
    u = records[records.model == "oldOwn"]
    rep = macro(u, ["AP"])[1].set_index("domain")
    ref["current"] = rep.AP
    ref["delta"] = ref.current - ref.own_AP
    ref["official_replay"] = z.xs(DN, level=1).AP
    save(
        "old_own",
        ref[["own_AP", "current", "delta", "AP", "official_replay"]].reset_index(),
    )
    np.testing.assert_allclose(ref.AP, ref.official_replay, atol=1e-9)
    return tab


def paired(tab, dist):
    bounds = []
    groups = []
    for d in DOMAIN:
        h = tab.loc[d]
        values = {
            m: dist[m][d] if d in ("PSM", "SWAT") else h[m].to_numpy()[W[d]].mean(1)
            for m in MODELS
        }
        for a, b in [(m, None) for m in MODELS] + contrasts():
            diff = h[a] - (h[b] if b else 0)
            boot = values[a] - (values[b] if b else 0)
            row = dict(
                domain=d,
                model=a,
                reference=b or "",
                delta=diff.mean(),
                **interval(boot),
            )
            if len(diff) > 1 and b:
                pos = diff.clip(lower=0)
                row.update(
                    wins=(diff > 0).sum(),
                    ties=(diff == 0).sum(),
                    losses=(diff < 0).sum(),
                    median=diff.median(),
                    top3_share=pos.nlargest(3).sum() / pos.sum()
                    if pos.sum() > 0
                    else np.nan,
                    without37=diff.drop("machine-3-7").mean() if d == "SMD" else np.nan,
                )
            bounds.append(row)
        if len(h) > 1:
            for m in MODELS:
                groups.append(
                    dict(
                        domain=d,
                        model=m,
                        recovered=(h[m] - h[TF]).mean() / (h[DN] - h[TF]).mean(),
                    )
                )
    save("paired_ap", bounds)
    save("recovery", groups)


if __name__ == "__main__":
    from ..conditional_response.campaign import wait

    wait(ROOT / "verified.json")
    start = time.monotonic()
    TH = read(ROOT / "frozen.json")["thresholds"]
    TASKS, MODELS, DIAG = data()
    TOP = masks()
    rng = np.random.default_rng(121802)
    W = {}
    for d, n in [("SMD", 28), ("SKAB", 33)]:
        W[d] = rng.integers(n, size=(1000, n))
    for d in ("PSM", "SWAT"):
        n = (len(TASKS[d][3]) + 1023) // 1024
        W[d] = rng.multinomial(n, np.ones(n) / n, size=1000)
    with mp.get_context("fork").Pool(14) as pool:
        results = pool.map(compute, MODELS + DIAG, chunksize=1)
        print("metrics", time.monotonic() - start)
        cache = ROOT / "blocks.npz"
        if not cache.exists():
            z = pool.map_async(draws, MODELS, chunksize=1)
        tab = tables(results)
        if not cache.exists():
            np.savez(
                cache,
                **{m: np.stack([p["PSM"], p["SWAT"]]) for m, p in zip(MODELS, z.get())},
            )
        with np.load(cache) as stored:
            paired(tab, {m: dict(zip(["PSM", "SWAT"], stored[m])) for m in MODELS})
    write(ROOT / "measure.json", dict(seconds=time.monotonic() - start))
    print("done")
