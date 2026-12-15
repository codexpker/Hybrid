"""Build public and controlled tables from sealed results without importing a model."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .objective_tables import DOC as PREVIOUS, MET, SEEDS, summarize, read

OLD = PREVIOUS.parent.parent
DOC = OLD / "generic_structure"
MODES = ("Own", "Time", "FrFT")
PAIRS = (("Time", "Own"), ("FrFT", "Time"), ("FrFT", "Own"))
NEW = [
    (mode, seed, stage)
    for mode in MODES[:2]
    for seed in SEEDS
    for stage in ("Z", "G")
    if (mode, seed, stage) != ("Time", 2025, "Z")
]


def save(name, data):
    data.to_csv(DOC / (name + ".csv"), index=False)


def load(name):
    return pd.read_csv(DOC / (name + ".csv"))


def collect(src, what):
    suffix = ".csv.gz" if what == "events" else ".csv"
    time = (
        pd.read_csv(OLD / (what + ".csv.gz"))
        .query("method=='C' and read=='official' and panel=='public' and stage=='Z'")
        .assign(mode="Time", seed=2025)
    )
    fr = (
        pd.read_csv(PREVIOUS / (("all_" if what == "events" else "") + what + suffix))
        .query("tag in ['Z','GenericS'] and method=='official' and panel=='public'")
        .copy()
    )
    fr["stage"] = fr.tag.map({"Z": "Z", "GenericS": "G"})
    fr["mode"] = "FrFT"
    cols = ["domain", "task", "file", "seed", "mode", "stage"]
    cols += (
        MET + ["points", "positives", "AP_ROC_check"]
        if what == "metrics"
        else ["start", "end", "length", "rank"]
    )
    chunks = [time[cols], fr[cols]]
    for m, s, k in NEW:
        b = pd.read_csv(src / f"{m}{s}{k}_{what}.csv")
        assert b["mode"].eq(m).all() and b.seed.eq(s).all() and b.stage.eq(k).all()
        chunks.append(b[cols])
    return pd.concat(chunks, ignore_index=True)


def public(src):
    rows = collect(src, "metrics")
    assert len(rows) == 18 * 64 and rows.AP_ROC_check.abs().max() < 1.0e-9
    assert (rows.groupby("task")[["points", "positives"]].nunique() == 1).all().all()
    save("segments", rows)
    keys = ["domain", "mode", "stage", "seed"]
    units = rows.groupby(keys + ["file"])[MET].mean().reset_index()
    assert (
        units.groupby(keys).size().reset_index()[0].values
        == units.groupby(keys)
        .size()
        .reset_index()
        .domain.map({"PSM": 1, "SWAT": 1, "SKAB": 33, "SMD": 28})
    ).all()
    save("units", units)
    save("unit_summary", summarize(units, ["domain", "mode", "stage", "file"], MET))
    absolute = units.groupby(keys)[MET].mean().reset_index()
    save("absolute", absolute)
    save("main", summarize(absolute, keys[:-1], MET))
    diffs = []
    spread = []
    for (domain, seed), group in units.groupby(["domain", "seed"]):
        values = group.set_index(["mode", "stage", "file"])[MET].sort_index()
        for (a, i), (b, j) in [
            ((a, k), (b, k)) for a, b in PAIRS for k in ("G", "Z")
        ] + [((a, "G"), (a, "Z")) for a in MODES]:
            diff = values.loc[(a, i)] - values.loc[(b, j)]
            name = f"{a}-{i} − {b}-{j}"
            assert np.isfinite(diff.values).all()
            diffs.append(diff.reset_index().assign(pair=name, domain=domain, seed=seed))
            if domain != "SMD":
                continue
            for metric in MET:
                x = diff[metric]
                pos = x[x > 0]
                spread.append(
                    dict(
                        pair=name,
                        seed=seed,
                        metric=metric,
                        mean=x.mean(),
                        median=x.median(),
                        wins=(x > 0).sum(),
                        ties=(x == 0).sum(),
                        losses=(x < 0).sum(),
                        top3=pos.nlargest(3).sum() / pos.sum() if len(pos) else np.nan,
                        leaders=" ".join(pos.nlargest(3).index),
                    )
                )
    u = pd.concat(diffs, ignore_index=True)
    save("unit_effects", u)
    save("unit_effect_summary", summarize(u, ["domain", "file", "pair"], MET))
    save("concentration", pd.DataFrame(spread))
    effects = u.groupby(["domain", "pair", "seed"])[MET].mean().reset_index()
    save("effects", effects)
    save("paired", summarize(effects, ["domain", "pair"], MET))
    a = u.query("domain=='SMD'").pivot(
        index=["file", "pair"], columns="seed", values="AP"
    )
    a = a.assign(wins=(a > 0).sum(axis=1), avg=a.mean(axis=1), sd=a.std(axis=1))
    save("smd", a.reset_index())
    base = (
        pd.read_csv(PREVIOUS / "absolute.csv")
        .query("panel=='public' and tag=='BaseS'")
        .assign(model="D Base-S")
    )
    paper = (
        pd.read_csv(PREVIOUS / "paper_reference.csv")
        .query("panel=='public'")
        .assign(model="Paper Z")
    )
    ref = pd.concat([base, paper], ignore_index=True)
    save("reference", ref[["domain", "seed", "model", *MET]])
    save("reference_summary", summarize(ref, ["model", "domain"], MET[:4]))
    events = collect(src, "events")
    g = (
        events.query("stage=='G'")
        .pivot(
            index=["domain", "file", "task", "seed", "start", "end", "length"],
            columns="mode",
            values="rank",
        )
        .reset_index()
    )
    assert not g.isna().any().any()
    for a, b in PAIRS:
        g[a + "-" + b] = g[a] - g[b]
    g.to_csv(
        DOC / "event_ranks.csv.gz",
        compression={"method": "gzip", "mtime": 0},
        index=False,
    )


def index(src):
    models = pd.DataFrame(read(src / "models.json"))
    assert len(models) == 24 and (~models.reused).sum() == 15
    save("models", models)
    b = pd.read_csv(PREVIOUS / "banks.csv").query("tag in ['Z','GenericS']").copy()
    b = b.assign(mode="FrFT", stage=b.tag.map({"Z": "Z", "GenericS": "G"}))
    t = (
        pd.read_csv(OLD / "banks.csv")
        .query("cell=='C' and stage=='Z'")
        .rename(columns={"max_discrepancy": "error"})
        .assign(mode="Time", seed=2025)
    )
    cols = [
        "mode",
        "stage",
        "seed",
        "model",
        "sha",
        "task",
        "start",
        "stop",
        "input",
        "panels",
        "seconds",
        "error",
    ]
    existing = [b[cols], t[cols]]
    for m, s, k in NEW:
        bank = pd.DataFrame(read(src / f"{m}{s}{k}.json"))
        assert len(bank) == 72
        existing.append(bank.assign(mode=m, seed=s, stage=k)[cols])
    allbanks = pd.concat(existing, ignore_index=True)
    check = allbanks.merge(
        models.query("kind=='real'"), on=["mode", "seed", "stage"], validate="m:1"
    )
    assert len(check) == len(allbanks) and (check.model == check.checkpoint).all()
    assert (allbanks.groupby("task").input.nunique() == 1).all()
    save("banks", allbanks)
    for key in ["curves", "fits", "check", "mechanism_banks", "weights"]:
        (DOC / (key + ".json")).write_bytes((src / (key + ".json")).read_bytes())
    perf = pd.DataFrame(read(src / "performance.json"))
    assert len(perf) == 72
    save("performance", perf)
    save(
        "performance_summary",
        summarize(perf, ["mode", "channels", "batch"], ["ms", "windows_s"]),
    )
    risk = pd.DataFrame(read(src / "normal.json"))
    assert len(risk) == 36
    save("normal", risk)
    save(
        "normal_summary",
        summarize(risk, ["mode", "domain", "stage"], ["native", "mse", "patch"]),
    )
    save(
        "bank_cost",
        allbanks.assign(windows=allbanks.stop - allbanks.start)
        .groupby(["mode", "stage", "seed"])[["seconds", "windows"]]
        .sum()
        .reset_index(),
    )
    weights = read(src / "weights.json")
    assert sorted(w["training"] for w in weights) == sorted(models.checkpoint)


def synthetic(src):
    for k in [
        "response",
        "synthetic",
        "synthetic_main",
        "synthetic_noise",
        "synthetic_effects",
        "synthetic_paired",
    ]:
        p = k + ".csv"
        (DOC / p).write_bytes((src / p).read_bytes())
    response = load("response")
    save(
        "response_mean",
        response.groupby("model")[["visible_rmse", "missing_rmse", "slope", "visible"]]
        .mean()
        .reset_index(),
    )
    keys = ["task", "read", "level"]
    s = load("synthetic_main").set_index(["model", *keys])
    for v in load("synthetic_effects").itertuples():
        a, b = v.pair.split("-")
        k = v.task, v.read, v.level
        np.testing.assert_allclose(
            s.loc[(a, *k), "auc"] - s.loc[(b, *k), "auc"], v.auc, atol=1e-10
        )
    for name in ("weak", "timing"):
        old = pd.read_csv(PREVIOUS.parent / (name + ".csv"))
        if name == "weak":
            old = old.query("sign=='both' and bank=='confirm'")
        for arm in ("SynBase", "SynRelation"):
            for rule in ("official", "A2"):
                for level in ("system", "local"):
                    ref = old[
                        (old.arm == arm) & (old.read == rule) & (old.level == level)
                    ]
                    np.testing.assert_allclose(
                        ref.auc.mean(),
                        s.loc[(arm, name, rule, level), "auc"],
                        atol=1.0e-10,
                    )


if __name__ == "__main__":
    src = Path(sys.argv[1])
    DOC.mkdir(exist_ok=True, parents=True)
    synthetic(src)
    if "syn" not in sys.argv:
        public(src)
        index(src)
