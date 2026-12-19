"""Controlled and cross-domain transfer. Average metrics only after per-map scoring."""

import time
import multiprocessing as mp
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
from ..tf_pool.mechanisms import g, named, summarize, rates, WEAK
from ..tf_pool.measure import strikes
from ..lag_masked.fusion_evaluate import RAW, events, labels, subset_metrics
from ..tf_pool.common import ROOT as V6, write
from .core import path, YEARS, ROOT, U, avg, read, sha, save


def validate():
    for y in YEARS:
        p = path(y)
        h = read(p / "seal.json")
        assert (
            h["seed"] == y
            and h["maps"] == sha(p / "maps.json")
            and h["control"] == sha(p / "control.npz")
        )
        assert read(p / "maps.json")["lock"] == sha(ROOT / "lock.json")
        for t, a in h["tasks"].items():
            assert (
                sha(p / (t + (".npz" if a["domain"] in ("SMD", "PSM") else ".npy")))
                == a["sha"]
            )


def panel(job):
    y, i = job
    h = read(path(y) / "seal.json")
    t = h["order"][i]
    key = dict(seed=y, mapping=t)
    maps = read(path(y) / "maps.json")["records"]
    cut = maps[t]["cut"][U] if i else maps["PSM"]["cut"]["Z"]
    ctrl = DATA[y]
    rows = []

    def add(k, s, p, idx=-1, bank=-1):
        lag, sig = g.STRATA[idx] if idx >= 0 else (0, 0)
        r = summarize(p, False)
        rows.append(
            dict(
                **key,
                task=k,
                direction=s,
                lag=lag,
                sigma=sig,
                bank=bank,
                auc=r["auc"],
                ap=r["ap"],
                **rates(*p, cut),
            )
        )

    for j in range(6):
        for task in WEAK:
            for s, p in named(ctrl[f"{task}_{j}"][i], "weak").items():
                add(task, s, p, j)
        for b in range(3):
            for s, p in named(ctrl[f"t{j}_{b}"][i], "timing").items():
                add("timing", s, p, j, b)
    index = ctrl["labels"]
    add(
        "step",
        "both",
        tuple(
            ctrl["ctrl"][i, (index[:, 2] == "step") & (index[:, 3] == q)][None, :]
            for q in ["normal", "legal_step"]
        ),
    )
    cross = []
    for name, (truth, scores) in RECS[y].items():
        a = h["tasks"][name]
        x = scores[i]
        r = subset_metrics(np.arange(len(x)), x, truth.astype(int), 0, len(x))
        v = dict(
            **key,
            domain=a["domain"],
            file=a["file"],
            record=name,
            threshold=cut,
            **r,
            **rates(x[~truth], x[truth], cut),
        )
        if name == "SWAT":
            lft, right = max(events(truth), key=lambda z: z[1] - z[0])
            assert (
                lft + a["start"] == 722828
                and (~truth[right : right + 192]).sum() == 192
            )
            keep = np.ones(len(x), bool)
            keep[lft:right] = False
            ranks = rankdata(x) / len(x)
            v.update(
                without=average_precision_score(truth[keep], x[keep]),
                onset=ranks[lft : lft + 32].mean(),
                sustain=ranks[lft + 32 : right].mean(),
                recovery=ranks[right : right + 192].mean(),
                **strikes(x[right : right + 192] > cut),
            )
        cross.append(v)
    return rows, cross


def stats(df, keys, fields):
    df = avg(df, ["mapping", *keys])
    assert len(df.mapping.unique()) == 30
    group = ["seed", *keys]
    z = df[df.mapping == "Z"].set_index(group)
    smd = df[df.mapping.str.startswith("machine-")]
    mean = smd.groupby(group)[fields].mean().reset_index().assign(mapping="SMD-mean")
    result = pd.concat([df, mean], ignore_index=True)
    for k in fields:
        result["delta_" + k] = (
            result[k] - result.set_index(group).index.map(z[k]).to_numpy()
        )
    worst = []
    for key, t in smd.groupby(group):
        for k in fields:
            if t[k].isna().all() or k in [
                "threshold",
                "points",
                "positives",
                "AP_ROC_check",
            ]:
                continue
            high = k in (
                "fpr5",
                "source_fpr",
                "recovery",
                "over",
                "alarms",
                "longest",
                "initial",
            ) or ("step" in key and k in ("auc", "ap", "source_tpr", "tpr_at"))
            row = t.sort_values(k, ascending=not high).iloc[0]
            worst.append(
                dict(zip(group, key))
                | dict(
                    metric=k,
                    mapping=row.mapping,
                    value=row[k],
                    delta=row[k] - z.loc[key, k],
                )
            )
    return result, pd.DataFrame(worst)


if __name__ == "__main__":
    start = time.monotonic()
    validate()
    DATA = {}
    RECS = {}
    for y in YEARS:
        DATA[y] = dict(np.load(path(y) / "control.npz"))
        RECS[y] = {}
        for t, a in read(path(y) / "seal.json")["tasks"].items():
            d = a["domain"]
            if d not in ("SKAB", "SWAT"):
                continue
            y0 = (
                pd.read_csv(RAW / a["file"], sep=";").anomaly.to_numpy()
                if d == "SKAB"
                else labels(t)
            )[a["start"] : a["end"]] > 0
            if y0.min() != y0.max():
                RECS[y][t] = (y0, np.load(path(y) / (t + ".npy"), mmap_mode="r"))
    with mp.get_context("fork").Pool(12) as pool:
        output = pool.map(
            panel, [(y, i) for y in YEARS for i in range(30)], chunksize=1
        )
    a, b = [pd.DataFrame([r for part in col for r in part]) for col in zip(*output)]
    save("strata", a)
    k = ["seed", "mapping", "task", "direction"]
    fields = ["auc", "ap", "source_fpr", "source_tpr", "fpr5", "tpr_at"]
    h = a.groupby(k, as_index=False)[fields].mean().assign(noise="both")
    sub = (
        a[a.sigma > 0]
        .assign(noise=lambda x: np.where(x.sigma < 0.1, "low", "high"))
        .groupby([*k, "noise"], as_index=False)[fields]
        .mean()
    )
    final, worst = stats(pd.concat([h, sub]), ["task", "direction", "noise"], fields)
    save("mechanisms", final)
    save("worst_mechanisms", worst)
    prior = pd.read_csv(V6 / "release/mechanisms.csv", dtype={"seed": str})
    prior = prior[(prior.model == "B3") & (prior.level == "system")].set_index(
        ["seed", "task", "direction"]
    )
    for r in final[(final.mapping == "Z") & (final.noise == "both")].itertuples():
        idx = (r.seed, r.task, "legal_step_both" if r.task == "step" else r.direction)
        for f in fields:
            assert abs(getattr(r, f) - prior.at[idx, f]) < 1e-10, (idx, f)
    save("transfer_segments", b)
    files = b.groupby(["seed", "mapping", "domain", "file"], as_index=False).mean(
        numeric_only=True
    )
    assert files.groupby(["seed", "mapping"]).size().eq(34).all()
    panel_files = avg(files, ["mapping", "domain", "file"])
    group = ["seed", "domain", "file"]
    mean = (
        panel_files[panel_files.mapping.str.startswith("machine-")]
        .groupby(group, as_index=False)
        .mean(numeric_only=True)
        .assign(mapping="SMD-mean")
    )
    save("transfer_files", pd.concat([panel_files, mean]))
    domains = files.groupby(["seed", "mapping", "domain"], as_index=False).mean(
        numeric_only=True
    )
    final, worst = stats(
        domains,
        ["domain"],
        [x for x in domains if x not in ("seed", "mapping", "domain")],
    )
    save("transfer", final)
    save("worst_transfer", worst)
    write(ROOT / "replay.json", dict(seconds=time.monotonic() - start))
    print("replayed")
