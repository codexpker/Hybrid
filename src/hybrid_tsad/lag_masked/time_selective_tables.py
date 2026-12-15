"""CPU reconstruction of U4 paired tables from the released numerical receipts."""

from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
from . import time_balance_tables as prior
from .time_adapt_tables import MET, macro, summarize, read

DOC = prior.DOC.parent / "time_selective"
KEY = prior.KEY
STAGES = prior.STAGES + ["U4"]
ID = KEY + ["stage"]


def get(name):
    return pd.read_csv(DOC / (name + ".csv"))


def save(name, f):
    f.to_csv(DOC / (name + ".csv"), index=False)


def both(name):
    return pd.concat([prior.get(name), get(name)], ignore_index=True)


def paired(x, key, cols, events=False):
    a = x.set_index(["stage"] + key).sort_index()
    assert a.index.is_unique
    u = a.loc["U4"]
    rows = []
    for k in prior.STAGES:
        b = a.loc[k]
        assert b.index.equals(u.index)
        r = u[cols] - b[cols]
        if events:
            r["normal_side"] = u[k + "_normal"]
            r["event_side"] = u[k + "_event"]
            np.testing.assert_allclose(
                r.official_rank, r.normal_side + r.event_side, atol=1e-10
            )
        rows.append(r.reset_index().assign(pair="U4-" + k))
    return pd.concat(rows, ignore_index=True)


def results():
    x = both("metrics")
    assert len(x) == 609 and x.AP_ROC_check.max() < 1e-9
    assert x.groupby(KEY)[["points", "positives", "events"]].nunique().eq(1).all().all()
    assert x.groupby(["seed", "stage"]).points.sum().eq(504575).all()
    assert x.groupby(["seed", "stage"]).events.sum().eq(276).all()
    assert np.isfinite(x.select_dtypes("number")).all().all()
    bank = both("banks").set_index(ID)
    assert bank.index.is_unique and len(bank) == 609
    assert bank.groupby("task")[["start", "stop", "input"]].nunique().eq(1).all().all()
    z = get("models")
    assert len(z) == 12 and z.training.nunique() == 12
    for row in z.itertuples():
        assert bank.loc[
            (bank.index.get_level_values("stage") == row.stage)
            & (bank.index.get_level_values("seed") == row.seed)
            & (
                (bank.index.get_level_values("domain") == row.domain)
                | (row.domain == "shared")
            )
        ].model.unique().tolist() == [row.training]
    assert len(read(DOC / "training.json")) == 6
    risks = both("risk")
    cols = MET + [
        "fpr",
        "tpr",
        "clean_fpr",
        "own_AP",
        "joint_AP",
        "read_AP",
        "event_rank",
        "read_rank",
    ]
    for g in ["clean", "event"]:
        a = (
            risks[risks.group == g]
            .set_index(ID)[
                ["own2", "joint2", "G", "official", "p99", "absolute", "cosine"]
            ]
            .add_prefix(g + "_")
        )
        x = x.join(a, on=ID, validate="1:1")
        cols += list(a)
    save("all_tasks", x)
    agg = macro(x, ["domain", "seed", "stage"], cols)
    save("by_seed", agg)
    save("main", summarize(agg, ["domain", "stage"], cols))
    diffs = paired(x, KEY, cols)
    save("device_pairs", diffs)
    save("device_means", summarize(diffs, ["domain", "task", "pair"], cols))
    eff = macro(diffs, ["domain", "seed", "pair"], cols)
    save("effects", eff)
    save("paired", summarize(eff, ["domain", "pair"], cols))
    rows = []
    for name, q in diffs[diffs.domain == "SMD"].groupby("pair"):
        for metric in MET + ["fpr", "tpr"]:
            a = q.pivot(index="task", columns="seed", values=metric)
            assert a.shape == (28, 3)
            a["avg"] = a.mean(axis=1)
            for seed, v in a.items():
                pos = v[v > 0].nlargest(3)
                rows.append(
                    dict(
                        pair=name,
                        metric=metric,
                        seed=seed,
                        mean=v.mean(),
                        median=v.median(),
                        sd=v.std(),
                        wins=sum(v > 0),
                        ties=sum(v == 0),
                        losses=sum(v < 0),
                        top3=pos.sum() / v[v > 0].sum() if len(pos) else np.nan,
                        top=" ".join(pos.index),
                    )
                )
    save("spread", pd.DataFrame(rows))


def events():
    e = both("events")
    keys = KEY + ["start", "end", "length"]
    cols = [
        "official_rank",
        "own_rank",
        "joint_rank",
        "read_rank",
        "official",
        "absolute",
        "cosine",
        "G",
        "own2",
        "joint2",
        "alarm_fraction",
    ]
    assert len(e) == 5796
    out = paired(e, keys, cols, events=True)
    save("event_pairs", out)
    g = out.groupby([k for k in keys if k != "seed"] + ["pair"])
    a = g[cols + ["normal_side", "event_side"]].mean()
    a["wins"] = g.official_rank.apply(lambda v: (v > 0).sum())
    save("event_summary", a.reset_index())
    p = e[e.domain == "PSM"].pivot_table(
        index=["start", "end", "length"], columns="stage", values="official_rank"
    )[STAGES]
    for k in prior.STAGES:
        p["U4-" + k] = p.U4 - p[k]
    post = get("PSM_post")
    q = post[post.group == "episode"].copy()
    assert len(q) == 150
    t = e[e.domain == "PSM"].set_index(["seed", "start", "stage"])
    for k in ["U0", "U1", "U3", "U4", "S"]:
        assert (
            q.set_index(["seed", "start"])
            .sort_index()
            .index.equals(t.xs(k, level=2).sort_index().index)
        )
        np.testing.assert_allclose(
            q.set_index(["seed", "start"])[k + "_rank"].sort_index(),
            t.xs(k, level=2).official_rank.sort_index(),
            atol=1e-10,
        )
    q = q.groupby("start")[["w", "w05", "w50", "w95"]].mean()
    p = p.reset_index().merge(q, on="start", validate="1:1")
    assert len(p) == 50
    save("PSM", p.sort_values("length", ascending=False))


def windows():
    groups = get("weight_groups")
    wide = groups.pivot(index=KEY, columns="group", values="w")
    paired_windows = wide.dropna(subset=["normal", "overlap"]).reset_index()
    matched = paired_windows.groupby(["domain", "seed"]).mean(numeric_only=True)
    for label in ("normal", "overlap"):
        z = groups[groups.group == label].merge(
            paired_windows[KEY], on=KEY, validate="1:1"
        )
        matched[label + "_count"] = z.groupby(["domain", "seed"]).n.sum()
    matched["tasks"] = paired_windows.groupby(["domain", "seed"]).size()
    save("weight_matched", matched.reset_index())
    smd = groups[groups.domain == "SMD"]
    a = get("all_tasks")
    ap = a[a.domain == "SMD"].pivot_table(index="task", columns="stage", values="AP")[
        STAGES
    ]
    for g in ("all", "normal", "overlap", "energy_high", "joint2_high"):
        ap["w_" + g] = smd[smd.group == g].groupby("task").w.mean()
    ap["w_energy_low"] = smd[smd.group == "energy_low"].groupby("task").w.mean()
    ap["energy"] = smd[smd.group == "all"].groupby("task").energy.mean()
    pairs = get("device_pairs")
    for k in prior.STAGES:
        ap["U4-" + k] = ap.U4 - ap[k]
        q = pairs[(pairs.domain == "SMD") & (pairs.pair == "U4-" + k)]
        ap["wins_" + k] = q.groupby("task").AP.apply(lambda v: (v > 0).sum())
    ap["prior"] = np.where(ap.U0 > ap.S, "benefited", "harmed")
    assert ap.groupby("prior").size().eq(14).all()
    save("SMD", ap.reset_index())
    special = {
        "high_energy": ["machine-3-4", "machine-2-3"],
        "priority": ["machine-3-10", "machine-3-6", "machine-2-5"],
    }
    cohorts = []
    for name, rows in list(ap.groupby("prior")) + [
        (k, ap.loc[v]) for k, v in special.items()
    ]:
        means = rows.mean(numeric_only=True)
        cohorts.append(
            dict(
                group=name,
                n=len(rows),
                **means.to_dict(),
                **{"above_" + k: int((rows.U4 > rows[k]).sum()) for k in prior.STAGES},
            )
        )
    save("cohorts", pd.DataFrame(cohorts))
    for name, keys in [
        ("weight_groups", ["domain", "seed", "group"]),
        ("weight_separation", ["domain", "seed", "subset"]),
    ]:
        data = get(name)
        stats = data.groupby(keys).mean(numeric_only=True)
        stats["tasks"] = data.groupby(keys).size()
        if name == "weight_separation":
            stats["estimable"] = data.groupby(keys).w.count()
        save(name + "_macro", stats.reset_index())


def contributions():
    key = ["domain", "seed", "stage", "step"]
    w = get("windows")
    c = pd.read_csv(DOC / "channels.csv.gz")
    a = get("steps").set_index(key).sort_index()
    assert len(a) == 24 and len(w) == 384 and len(c) == 12096
    assert c.weight.between(0.2, 1).all()
    first = a.reset_index().query("step==1").set_index(key[:3])
    log = get("training")
    head = log.query("step==1").set_index(key[:3]).sort_index()
    np.testing.assert_allclose(first.grad, head.grad, rtol=2e-5, atol=1e-6)
    for f in [c, w]:
        np.testing.assert_allclose(
            f.groupby(key).projection.sum(), a.projection, rtol=1e-3, atol=2e-5
        )
    assert (
        both("windows")
        .groupby(["domain", "seed", "step", "slot"])[["task", "end"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    w["mass"] = w.pre / w.groupby(key).pre.transform("sum")
    w["before_mass"] = w.raw / w.groupby(key).raw.transform("sum")
    w["w"] = 16 * w.pre / w.raw
    np.testing.assert_allclose(
        w.w,
        c.groupby(key + ["slot"])
        .weight.mean()
        .reindex(pd.MultiIndex.from_frame(w[key + ["slot"]]))
        .values,
        rtol=1e-5,
    )
    w["flagged_mass"] = w.mass * w.task.isin(["machine-3-4", "machine-2-3"])
    a = a.join(
        w.groupby(key).agg(
            max_share=("mass", "max"),
            high_pair=("flagged_mass", "sum"),
            max_raw_share=("before_mass", "max"),
        )
    )
    save("window_shares", w)
    u = (
        w.groupby(["domain", "task", "seed"])
        .agg(
            n=("mass", "size"),
            raw_share=("before_mass", "mean"),
            share=("mass", "mean"),
            weight=("w", "mean"),
            peak=("mass", "max"),
            mean_projection=("projection", "mean"),
        )
        .reset_index()
    )
    save("gradient_devices", u)
    assert u.groupby(["seed", "domain"]).size().unstack().eq([1, 28]).all().all()
    a = a.reset_index()
    a = pd.concat([a, prior.get("gradients")[a.columns]])
    save("gradients", a)
    save(
        "gradient_means",
        a.drop(columns=["seed", "step"])
        .groupby(["domain", "stage"])
        .mean(numeric_only=True)
        .reset_index(),
    )
    v = both("validation")
    save(
        "source_summary",
        summarize(
            v,
            ["domain", "stage"],
            ["loss", "native", "proxy_auc", "TEP_loss", "HAI_loss", "cut"],
        ),
    )
    save(
        "clipping",
        pd.concat(
            [
                both("training"),
                pd.read_csv(prior.OLD / "training.csv")
                .query("stage=='U'")
                .assign(stage="U0"),
            ]
        )
        .groupby(key[:3])
        .grad.agg(n="size", median="median", peak="max", clips=lambda v: (v > 1).sum())
        .reset_index(),
    )


def assemble(path):
    DOC.mkdir(exist_ok=True, parents=True)
    if path:
        for f in Path(path).iterdir():
            if f.name == "channels.csv":
                pd.read_csv(f).to_csv(
                    DOC / "channels.csv.gz",
                    index=False,
                    compression=dict(method="gzip", mtime=0),
                )
            elif f.suffix in [".json", ".csv"]:
                shutil.copyfile(f, DOC / f.name)
    results()
    events()
    windows()
    contributions()


if __name__ == "__main__":
    assemble(sys.argv[1] if len(sys.argv) > 1 else None)
