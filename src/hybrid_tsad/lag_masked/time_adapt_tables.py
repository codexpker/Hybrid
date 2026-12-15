"""Regenerate all paired and descriptive tables from numerical receipts, CPU only."""

from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
from .objective_tables import MET, SEEDS, summarize, read, DOC as LAST

HERE = LAST.parent.parent
DOC = HERE / "time_adapt"
COMPARE = [("U", "S"), ("U", "Z"), ("S", "Z")]
UNITS = ["domain", "task", "seed"]
ID = UNITS + ["stage"]


def save(name, f):
    f.to_csv(DOC / (name + ".csv"), index=False)


def data(name):
    return pd.read_csv(DOC / (name + ".csv"))


def differences(frame, keys, cols):
    h = frame.set_index(["stage", *keys])[cols].sort_index()
    assert h.index.is_unique
    ds = []
    for a, b in COMPARE:
        assert h.loc[a].index.equals(h.loc[b].index)
        ds.append((h.loc[a] - h.loc[b]).reset_index().assign(pair=a + "-" + b))
    return pd.concat(ds, ignore_index=True)


def macro(q, key, cols):
    g = q.groupby(key)
    sizes = g.size().reset_index()
    np.testing.assert_array_equal(sizes[0], sizes.domain.map({"PSM": 1, "SMD": 28}))
    return g[cols].mean().reset_index()


def overall():
    x = data("metrics")
    assert len(x) == 261 and x.filter(like="check").abs().values.max() < 1e-9
    assert x.groupby("task")[["points", "positives"]].nunique().eq(1).all().all()
    cols = [c for c in x if c not in ID and "check" not in c]
    assert np.isfinite(x[cols].values).all()
    u = macro(x, ["domain", "seed", "stage"], cols)
    save("by_seed", u)
    save("main", summarize(u, ["domain", "stage"], cols))
    q = differences(x, UNITS, cols)
    save("device_pairs", q)
    eff = macro(q, ["domain", "seed", "pair"], cols)
    save("effects", eff)
    save("paired", summarize(eff, ["domain", "pair"], cols))
    save("device_summary", summarize(q, ["domain", "task", "pair"], cols))
    for name, df, key in [
        ("risk", data("risk"), ["group"]),
        ("monitors", data("monitors"), ["group"]),
    ]:
        metrics = [c for c in df if c not in ID + key]
        summary = macro(df, ["domain", "seed", "stage", *key], metrics)
        save(name + "_seed", summary)
        save(name + "_summary", summarize(summary, ["domain", "stage", *key], metrics))
        save(name + "_pairs", differences(df, [*UNITS, *key], metrics))
    x = q[q.domain == "SMD"]
    rows = []
    for pair, v in x.groupby("pair"):
        for metric in MET:
            h = v.pivot(index="task", columns="seed", values=metric)
            assert h.shape == (28, 3)
            h["avg"] = h.mean(axis=1)
            for col, y in h.items():
                plus = y[y > 0].sort_values(ascending=False)
                rows.append(
                    dict(
                        pair=pair,
                        seed=col,
                        metric=metric,
                        avg=y.mean(),
                        median=y.median(),
                        device_sd=y.std(),
                        wins=(y > 0).sum(),
                        losses=(y < 0).sum(),
                        ties=(y == 0).sum(),
                        top3=plus.head(3).sum() / plus.sum() if len(plus) else np.nan,
                        contributors=" ".join(plus.index[:3]),
                    )
                )
    save("spread", pd.DataFrame(rows))
    j = x[x.pair == "U-S"].pivot(index="task", columns="seed", values="AP")
    j["wins"] = (j > 0).sum(axis=1)
    j["delta"] = j[list(SEEDS)].mean(axis=1)
    j["sd"] = j[list(SEEDS)].std(axis=1)
    sep = (
        data("devices")
        .query("domain=='SMD'")
        .groupby("task")
        .mean(numeric_only=True)
        .drop(columns="seed")
    )
    r = data("risk_pairs").query("domain=='SMD' and pair=='U-S'")
    for group, v in r.groupby("group"):
        sep = sep.join(
            v.groupby("task")[
                ["G", "joint2", "joint2_median", "own2", "official", "p99"]
            ]
            .mean()
            .add_prefix(group + "_")
        )
    sep = sep.join(
        x[x.pair == "U-S"]
        .groupby("task")[
            ["read_AP", "official_rank", "official_rank_weighted", "ROC_AUC"]
        ]
        .mean()
    )
    j = j.join(sep).sort_values("delta")
    save("SMD", j.reset_index())
    save(
        "associations",
        j[["delta", *sep.columns]]
        .corr(method="spearman")
        .delta.reset_index()
        .rename(columns={"index": "feature", "delta": "rho"}),
    )
    a = data("events")
    keys = UNITS + ["start", "end", "length"]
    cols = [c for c in a if c not in keys + ["stage"] and not c.startswith("vs")]
    paired = differences(a, keys, cols)
    parts = []
    for first, second in COMPARE:
        g = a[a.stage == first].set_index(keys)
        e = g[[f"vs{second}_normal", f"vs{second}_event"]].copy()
        e.columns = ["normal_change", "event_change"]
        parts.append(e.reset_index().assign(pair=first + "-" + second))
    paired = paired.merge(pd.concat(parts), on=[*keys, "pair"], validate="1:1")
    np.testing.assert_allclose(
        paired.official_rank, paired.normal_change + paired.event_change, atol=1e-10
    )
    save("event_pairs", paired)
    key = [c for c in keys if c != "seed"] + ["pair"]
    h = paired.groupby(key)
    a = h[cols + ["normal_change", "event_change"]].mean()
    a["wins"] = h.official_rank.apply(lambda x: (x > 0).sum())
    a["losses"] = h.official_rank.apply(lambda x: (x < 0).sum())
    save(
        "event_summary", a.reset_index().sort_values(["pair", "task", "official_rank"])
    )
    old = pd.read_csv(
        HERE.parent / "u_repeats/tables/table2_original_seed_absolute.csv"
    )
    old = (
        old.query("domain in ['PSM','SMD'] and arm=='C' and mode in ['Z','S','U']")
        .rename(columns={"mode": "stage"})
        .assign(model="Paper")
    )
    fr = (
        pd.read_csv(LAST / "query.csv")
        .query("method=='official' and tag in ['Z','GenericS','GenericU']")
        .copy()
    )
    fr = fr.assign(stage=fr.tag.str[-1], model="FrFT-G")
    ref = pd.concat([old, fr, u.assign(model="Time-G")])[
        ["model", "domain", "seed", "stage", *MET[:4]]
    ]
    assert len(ref) == 45 and not ref.isna().any().any()
    save("context", ref)


def controlled():
    c = data("controlled")
    assert len(c) == 435
    keys = ["domain", "seed", "rate"]
    a = macro(c, keys, [k for k in c if k not in keys + ["task"]])
    n = c.groupby(keys).AP.count().reset_index(name="usable")
    a = a.merge(n, on=keys)
    assert not c.AP.isna().any()
    z = data("movement")
    a = a.merge(z[z.step == 2000][keys + ["move", "final_from_clean"]], on=keys)
    for col in ["AP", "ROC_AUC", "clean_joint2", "event_joint2", "clean_G", "event_G"]:
        a["diff_" + col] = a[col] - a.groupby(["domain", "seed"])[col].transform(
            "first"
        )
    save("sensitivity", a)
    save(
        "sensitivity_summary",
        summarize(a, ["domain", "rate"], [k for k in a if k not in keys]),
    )


def validate():
    x = data("models")
    old = pd.read_csv(HERE / "generic_structure/models.csv").query(
        "mode=='Time' and kind=='real'"
    )
    assert len(x) == 12 and set(old.checkpoint) == set(x.query("stage!='U'").training)
    m = data("banks")
    archive = pd.read_csv(HERE / "generic_structure/banks.csv").query("mode=='Time'")
    assert (
        len(m) == 261
        and set(m.archive.dropna()) <= set(archive.sha)
        and m.archive.count() == 174
    )
    assert (m.groupby("task").input.nunique() == 1).all()
    for obj in read(DOC / "training.json"):
        seed = obj["seed"]
        original = old[old.stage.eq("G") & old.seed.eq(seed)].iloc[0]
        assert (
            obj["config"] == original.config
            and obj["plan"] == original.plan
            and obj["parent"] == original.parent
        )
        assert abs(obj["weight"] - original.weight) < 1e-10
    inp = read(DOC / "inputs.json")
    assert len(inp) == 6
    for domain in ["PSM", "SMD"]:
        assert len({i["plan"] for i in inp if i["domain"] == domain}) == 1
    assert len(data("replays")) == 6
    assert len(read(DOC / "equivalence.json")) == 6


if __name__ == "__main__":
    src = Path(sys.argv[1])
    for f in sorted(src.iterdir()):
        if f.suffix in (".csv", ".json"):
            shutil.copyfile(f, DOC / f.name)
    controlled()
    overall()
    validate()
