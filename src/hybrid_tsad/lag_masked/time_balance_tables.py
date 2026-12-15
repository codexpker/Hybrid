"""Reproduce Time-G matched results from exported numerical records (CPU only)."""

import sys
from pathlib import Path
import shutil
import pandas as pd
import numpy as np
from .time_adapt_tables import DOC as OLD, macro, summarize, read, MET

DOC = OLD.parent / "time_balance"
KEY = ["domain", "task", "seed"]
STAGES = ["Z", "S", "U0", "U1", "U2", "U3"]
PAIRS = [(a, b) for a in STAGES for b in STAGES[: STAGES.index(a)]]


def get(name):
    return pd.read_csv(DOC / (name + ".csv"))


def save(name, f):
    f.to_csv(DOC / (name + ".csv"), index=False)


def contrasts(f, units, cols):
    h = f.set_index(["stage", *units])[cols].sort_index()
    assert h.index.is_unique
    rows = []
    for a, b in PAIRS:
        assert h.loc[a].index.equals(h.loc[b].index)
        rows.append((h.loc[a] - h.loc[b]).reset_index().assign(pair=a + "-" + b))
    interaction = h.loc["U3"] - h.loc["U2"] - h.loc["U1"] + h.loc["U0"]
    return pd.concat(
        rows + [interaction.reset_index().assign(pair="interaction")], ignore_index=True
    )


def overall():
    x = get("metrics")
    assert len(x) == 522 and x.AP_ROC_check.max() < 1e-9
    assert (
        x.groupby("task")[["points", "positives", "events"]].nunique().eq(1).all().all()
    )
    assert x.groupby(["seed", "stage"]).points.sum().eq(504575).all()
    assert x.groupby(["seed", "stage"]).events.sum().eq(276).all()
    assert np.isfinite(x.select_dtypes("number")).all().all()
    old = (
        pd.read_csv(OLD / "metrics.csv")
        .replace({"stage": {"U": "U0"}})
        .set_index(KEY + ["stage"])
        .sort_index()
    )
    ids = x.set_index(KEY + ["stage"])
    check = MET + ["own_AP", "joint_AP", "read_AP"]
    np.testing.assert_allclose(
        ids.loc[old.index, check], old[check], atol=1e-12, rtol=0
    )
    a = get("banks").set_index(KEY + ["stage"])
    b = (
        pd.read_csv(OLD / "banks.csv")
        .replace({"stage": {"U": "U0"}})
        .set_index(KEY + ["stage"])
    )
    assert a.loc[b.index, "sha"].equals(b.sha)
    assert a.groupby("task").input.nunique().eq(1).all()
    stats = MET + [
        "fpr",
        "tpr",
        "clean_fpr",
        "own_AP",
        "joint_AP",
        "read_AP",
        "event_rank",
        "read_rank",
    ]
    risks = get("risk")
    for g in ("clean", "event"):
        sub = risks[risks.group == g].set_index(KEY + ["stage"])[
            ["own2", "joint2", "G", "official", "p99", "absolute", "cosine"]
        ]
        sub.columns = [g + "_" + k for k in sub]
        stats += list(sub)
        x = x.join(sub, on=KEY + ["stage"], validate="1:1")
    agg = macro(x, ["domain", "seed", "stage"], stats)
    save("by_seed", agg)
    save("main", summarize(agg, ["domain", "stage"], stats))
    pairs = contrasts(x, KEY, stats)
    save("device_pairs", pairs)
    save("device_means", summarize(pairs, ["domain", "task", "pair"], stats))
    eff = macro(pairs, ["domain", "seed", "pair"], stats)
    save("effects", eff)
    save("paired", summarize(eff, ["domain", "pair"], stats))
    rows = []
    for name, q in pairs[pairs.domain == "SMD"].groupby("pair"):
        for metric in MET + ["fpr", "tpr"]:
            a = q.pivot(index="task", columns="seed", values=metric)
            assert a.shape == (28, 3)
            a["avg"] = a.mean(axis=1)
            for seed, v in a.items():
                pos = v[v > 0].sort_values(ascending=False)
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
                        top3=pos.head(3).sum() / pos.sum() if len(pos) else np.nan,
                        top=" ".join(pos.index[:3]),
                    )
                )
    save("spread", pd.DataFrame(rows))
    ap = x.query("domain=='SMD'").pivot_table(
        index="task", columns="stage", values="AP"
    )[STAGES]
    for a in STAGES[2:]:
        for b in ["S", "Z", "U0"]:
            if a == b:
                continue
            pair = a + "-" + b
            ap[pair] = ap[a] - ap[b]
            ap[pair + "_wins"] = (
                pairs.query("domain=='SMD' and pair==@pair")
                .groupby("task")
                .AP.apply(lambda v: (v > 0).sum())
            )
    save("SMD", ap.reset_index())
    oldpos = ap["U0-S"] > 0
    cohorts = []
    for name, index in [
        ("benefited", oldpos),
        ("harmed", ~oldpos),
        ("priority", ap.index.isin(["machine-3-10", "machine-3-6", "machine-2-5"])),
    ]:
        g = ap[index]
        for k in STAGES[2:]:
            cohorts.append(
                dict(
                    group=name,
                    n=len(g),
                    stage=k,
                    AP=g[k].mean(),
                    vs_S=(g[k] - g.S).mean(),
                    vs_U0=(g[k] - g.U0).mean(),
                    above_S=(g[k] > g.S).sum(),
                    above_U0=(g[k] > g.U0).sum(),
                )
            )
    save("cohorts", pd.DataFrame(cohorts))


def attributed():
    e = get("events")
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
    assert len(e) == 4968
    g = e.set_index(keys + ["stage"])
    out = contrasts(e, keys, cols)
    parts = []
    for a, b in PAIRS:
        v = g.xs(a, level="stage")[[b + "_normal", b + "_event"]].copy()
        v.columns = ["normal_side", "event_side"]
        parts.append(v.reset_index().assign(pair=a + "-" + b))
    out = out.merge(pd.concat(parts), how="left", on=keys + ["pair"], validate="1:1")
    pairs = out[out.pair != "interaction"]
    np.testing.assert_allclose(
        pairs.official_rank, pairs.normal_side + pairs.event_side, atol=1e-10
    )
    save("event_pairs", out)
    group = out.groupby([k for k in keys if k != "seed"] + ["pair"])
    avg = group[cols + ["normal_side", "event_side"]].mean()
    avg["wins"] = group.official_rank.apply(lambda v: (v > 0).sum())
    avg["losses"] = group.official_rank.apply(lambda v: (v < 0).sum())
    save("event_summary", avg.reset_index())
    p = e[e.domain == "PSM"].pivot_table(
        index=["start", "end", "length"], columns="stage", values="official_rank"
    )[STAGES]
    assert len(p) == 50
    for k in STAGES[2:]:
        p[k + "-S"] = p[k] - p.S
        p[k + "-U0"] = p[k] - p.U0
    save("PSM", p.reset_index().sort_values("length", ascending=False))


def contribution():
    w = get("windows")
    c = pd.read_csv(DOC / "channels.csv.gz")
    a = get("steps")
    assert len(a) == 96 and len(w) == 1536 and len(c) == 48384
    assert get("probes").snapshot_version.eq(2).all()
    id_cols = ["domain", "stage", "seed"]
    train = get("training")
    prior = pd.read_csv(OLD / "training.csv").query("stage=='U'").assign(stage="U0")
    logs = pd.concat([train, prior], ignore_index=True)
    head = logs.loc[logs.step == 1].set_index(id_cols).sort_index()
    trial = a.loc[a.step == 1].set_index(id_cols).sort_index()
    assert trial.index.equals(head.index)
    np.testing.assert_allclose(trial.grad, head.grad, rtol=2e-5, atol=1e-6)
    save(
        "first_step",
        trial[["model", "grad"]]
        .assign(original=head.grad, absolute_error=(trial.grad - head.grad).abs())
        .reset_index(),
    )
    log_summary = logs.groupby(id_cols).agg(
        n=("grad", "size"),
        clip_count=("grad", lambda x: (x > 1.0).sum()),
        peak=("grad", "max"),
        median=("grad", "median"),
    )
    save("clipping", log_summary.reset_index())
    key = ["domain", "seed", "stage", "step"]
    win = key + ["slot"]
    assert w.groupby(key).size().eq(16).all()
    assert (
        w.groupby(["domain", "seed", "step", "slot"])
        .agg({"task": "nunique", "end": "nunique"})
        .eq(1)
        .all()
        .all()
    )
    assert c.groupby(win).size().min() > 1
    for df in [c, w]:
        pr = df.groupby(key).projection.sum()
        np.testing.assert_allclose(
            pr, a.set_index(key).projection.sort_index(), rtol=1e-3, atol=2e-5
        )
    w["mass"] = w.pre / w.groupby(key).pre.transform("sum")
    w["energy_mass"] = w.energy / w.groupby(key).energy.transform("sum")
    w["before_mass"] = w.raw / w.groupby(key).raw.transform("sum")
    w["is_high"] = w.task.isin(["machine-3-4", "machine-2-3"])
    w["clipped"] = w.cap < 1
    w["flagged_mass"] = w.mass * w.is_high
    save("window_shares", w)
    grouped = w.groupby(key)
    a = a.set_index(key).join(
        grouped.agg(
            max_share=("mass", "max"),
            high_pair=("flagged_mass", "sum"),
            max_raw_share=("before_mass", "max"),
            peak_energy_share=("energy_mass", "max"),
            capped=("clipped", "mean"),
            attenuated=("channel_fraction", "mean"),
        )
    )
    c["share"] = c.pre / c.groupby(win).pre.transform("sum")
    a["max_channel"] = c.groupby(win).share.max().groupby(key).mean()
    a["channel_top"] = c.groupby(key).pre.max() / c.groupby(key).pre.sum()
    a["clipped"] = (a["clip"] < 1).astype(float)
    save("gradients", a.reset_index())
    by = a.reset_index().groupby(key[:3]).mean(numeric_only=True).reset_index()
    save("gradient_seed", by)
    save(
        "gradient_means",
        by.drop(columns=["seed", "step"])
        .groupby(["domain", "stage"])
        .mean(numeric_only=True)
        .reset_index(),
    )
    save(
        "device_gradient",
        w.groupby(["domain", "task", "stage", "seed"])
        .agg(
            n=("mass", "size"),
            share=("mass", "sum"),
            mean_share=("mass", "mean"),
            mean_energy=("energy", "mean"),
            mean_norm=("pre", "mean"),
            mean_clipped_norm=("post", "mean"),
            projection=("projection", "mean"),
        )
        .reset_index(),
    )
    save(
        "channel_gradient",
        c.groupby(["domain", "task", "channel", "stage", "seed"])[
            ["raw", "weight", "pre", "post", "share", "projection"]
        ]
        .mean()
        .reset_index(),
    )
    energy = get("energy")
    assert len(energy) == 1044
    save(
        "energy_summary",
        energy.groupby(["domain", "task", "stage", "percentile"])[
            ["energy", "raw", "after_channels", "effective"]
        ]
        .mean()
        .reset_index(),
    )
    val = get("validation")
    save(
        "source_summary",
        summarize(
            val,
            ["domain", "stage"],
            [n for n in val if n not in ["domain", "seed", "stage", "checkpoint"]],
        ),
    )
    models = get("models")
    assert len(models) == 30 and models.training.nunique() == 30
    assert len(read(DOC / "training.json")) == 18
    assert models[models.stage.str.startswith("U")].step.eq(2000).all()
    save(
        "cost",
        models[models.stage.isin(["U1", "U2", "U3"])]
        .groupby(["domain", "stage"])
        .seconds.agg(["mean", "min", "max", "sum"])
        .reset_index(),
    )


if __name__ == "__main__":
    DOC.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1:
        for path in Path(sys.argv[1]).iterdir():
            if path.name == "channels.csv":
                pd.read_csv(path).to_csv(
                    DOC / "channels.csv.gz",
                    index=False,
                    compression=dict(method="gzip", mtime=0),
                )
            elif path.suffix in [".json", ".csv"]:
                shutil.copyfile(path, DOC / path.name)
    overall()
    attributed()
    contribution()
