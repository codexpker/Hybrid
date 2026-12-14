"""Aggregate after all endpoints and score banks are sealed, no model imports."""

from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
import pandas as pd

OLD = Path(
    "docs/experiments/lag_masked/range_restoration/innovation_read/correspondence"
)
DOC = OLD / "repeat"
SEEDS = (2025, 2026, 2027)
MET = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5"]
OBJ = ("Base", "Relation", "Generic")
PUB = [("GenericS", "BaseS"), ("RelationS", "BaseS"), ("RelationS", "GenericS")] + [
    (t + "S", "Z") for t in OBJ
]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(name, frame):
    frame.to_csv(DOC / (name + ".csv"), index=False)


def summarize(data, keys, cols):
    g = data.groupby(keys, sort=False)
    assert (g.seed.nunique() == 3).all() and (g.size() == 3).all()
    out = g[cols].agg(["mean", "std", "min", "max"])
    out.columns = ["_".join(pair) for pair in out.columns]
    return out.reset_index()


def join(data_root, table):
    def path(s):
        if s == 2025:
            return OLD / (table + (".csv.gz" if table == "events" else ".csv"))
        return data_root / str(s) / "tables" / (table + ".csv")

    return pd.concat(
        [pd.read_csv(path(s)).assign(seed=s) for s in SEEDS], ignore_index=True
    )


def index(root):
    models = pd.DataFrame(read(root / "models.json"))
    initial = pd.DataFrame(read(root / "initial.json"))
    assert len(models) == 21 and len(initial) == 3
    save("models", models)
    save("first", pd.DataFrame(read(root / "first.json")))
    if (root / "weights.json").exists():
        w = pd.DataFrame(read(root / "weights.json"))
        assert (
            len(
                w.merge(models, on=["seed", "tag"], validate="1:1").query(
                    "training==checkpoint"
                )
            )
            == 21
        )
        (DOC / "weights.json").write_bytes((root / "weights.json").read_bytes())
    save("initial", initial)
    cfg = []
    curves = []
    for s in SEEDS:
        if s == 2025:
            fixed = next(
                row
                for row in read(OLD / "calibration.json")
                if row["kind0"] == "real" and row["source"] == "fixed"
            )
        else:
            fixed = read(root / str(s) / "real/fixed.json")
            for i in read(root / str(s) / "Z/curve.json"):
                curves.append(dict(seed=s, **i))
        cfg.append(dict(seed=s, **fixed))
    (DOC / "calibration.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf8"
    )
    save("source_curves", pd.DataFrame(curves))
    b = join(root, "banks")
    old = pd.read_csv(OLD.parent / "banks.csv")
    old = old[old.cell == "D"].copy()
    old["tag"] = old.stage.map({"Z": "Z", "U": "BaseU", "S": "BaseS"})
    assert len(old) == 69 and not old.tag.isna().any()
    old = old.assign(seed=2025, error=old.max_discrepancy)[b.columns]
    banks = pd.concat([b, old], ignore_index=True)
    assert len(b) == 213 + 582
    check = banks.merge(
        models[["tag", "seed", "checkpoint"]],
        on=["tag", "seed"],
        validate="m:1",
        how="left",
    )
    assert (check.checkpoint == check.model).all()
    assert (banks.groupby("task").input.nunique() == 1).all()
    save("banks", banks)
    for s in SEEDS[1:]:
        p = root / str(s)
        assert (
            sha256((p / "tables/metrics.csv").read_bytes()).hexdigest()
            == read(p / "complete.json")["metrics"]
        )
        for row in (p / "banks").glob("*/*.json"):
            assert (
                read(row)["sha"]
                == sha256(row.with_suffix(".npz").read_bytes()).hexdigest()
            )
    b = b[b.seed != 2025].copy()
    b["windows"] = b.stop - b.start
    cost = b.groupby(["seed", "tag"])[["windows", "seconds"]].sum().reset_index()
    cost["rate"] = cost.windows / cost.seconds
    save("cost", cost)
    hold = [
        pd.read_csv(OLD / "heldout.csv").query("domain!='Synthetic'").assign(seed=2025)
    ]
    for s in SEEDS[1:]:
        hold.extend(
            pd.read_csv(p).assign(seed=s)
            for p in (root / str(s) / "tables").glob("hold_*.csv")
        )
    h = pd.concat(hold)
    assert len(h) == 84
    save("source_holdout", h.sort_values(["seed", "tag", "domain", "proxy"]))


def reference(m):
    # The archived confirmation file already includes 2025. Only take original axes.
    rr = OLD.parents[1]
    c = pd.concat(
        [
            pd.read_csv(rr / d / "sealed/entity.csv")
            for d in ("confirmation", "u_repeats")
        ]
    )
    c = c.query(
        "arm=='C' and axis=='original' and ((panel=='public' and mode=='Z') or (panel=='query' and task=='PSM' and mode in ['Z','U','S']))"
    )
    counts = m.loc[
        (m.method == "official") & (m.domain != "SKAB"),
        ["task", "panel", "points", "positives"],
    ].drop_duplicates()
    ck = c.merge(counts, on=["task", "panel", "points", "positives"], validate="m:1")
    assert len(ck) == len(c) == 99
    ref = c.groupby(["seed", "panel", "domain", "mode"])[MET[:4]].mean().reset_index()
    sk = (
        pd.read_csv(rr / "factorial/skab/seeds.csv")
        .query("arm=='C'")
        .drop(columns=["arm"])
    )
    ref = pd.concat(
        [ref, sk.assign(panel="public", domain="SKAB", mode="Z")], ignore_index=True
    )
    assert len(ref) == 21
    base = (
        pd.read_csv(OLD.parent / "absolute.csv")
        .query("method=='original' and read=='official'")
        .rename(columns={"stage": "mode"})
    )
    r = base.merge(ref.query("seed==2025"), on=["panel", "domain", "mode"])
    assert len(r) == 7
    np.testing.assert_allclose(
        r[[k + "_x" for k in MET[:4]]], r[[k + "_y" for k in MET[:4]]], atol=1e-8
    )
    save("paper_reference", ref)
    save("paper_summary", summarize(ref, ["panel", "domain", "mode"], MET[:4]))
    return ref


def contrasts(m):
    keys = ["seed", "panel", "domain", "tag", "file"]
    o = m[m.method == "official"]
    unit = o.groupby(keys)[MET].mean().reset_index()
    save("units", unit)
    save(
        "unit_absolute_summary",
        summarize(unit, ["panel", "domain", "tag", "file"], MET),
    )
    main = unit.groupby(keys[:-1])[MET].mean().reset_index()
    assert len(main) == 23 * 3
    save("absolute", main)
    save("main", summarize(main, ["panel", "domain", "tag"], MET))
    pub = unit.query("panel=='public'")
    details = []
    for ids, block in pub.groupby(["seed", "domain"]):
        seed, domain = ids
        assert (
            block.file.nunique() == {"PSM": 1, "SWAT": 1, "SMD": 28, "SKAB": 33}[domain]
        )
        v = block.set_index(["tag", "file"])[MET]
        for a, b in PUB:
            diff = v.loc[a] - v.loc[b]
            assert not diff.isna().any().any()
            details.append(
                diff.reset_index().assign(domain=domain, seed=seed, pair=a + "-" + b)
            )
    raw = pd.concat(details, ignore_index=True)
    save("paired_units", raw)
    public = raw.groupby(["seed", "domain", "pair"])[MET].mean().reset_index()
    save("public_effects", public)
    save("public_summary", summarize(public, ["domain", "pair"], MET))
    smd = raw[raw.domain == "SMD"]
    wide = smd.pivot(index=["file", "pair"], columns="seed", values="AP")
    wide["avg"] = wide.mean(axis=1)
    wide["sd"] = wide[list(SEEDS)].std(axis=1)
    wide["wins"] = (wide[list(SEEDS)] > 0).sum(axis=1)
    save("smd", wide.reset_index())
    save("unit_summary", summarize(raw, ["domain", "file", "pair"], MET))
    spread = []
    for (seed, domain, pair), g in raw.groupby(["seed", "domain", "pair"]):
        if len(g) < 4:
            continue
        for metric in MET:
            s = g.set_index("file")[metric]
            pos = s[s > 0]
            spread.append(
                dict(
                    seed=seed,
                    domain=domain,
                    pair=pair,
                    metric=metric,
                    n=len(s),
                    mean=s.mean(),
                    sd_device=s.std(),
                    median=s.median(),
                    wins=len(pos),
                    ties=(s == 0).sum(),
                    losses=(s < 0).sum(),
                    top3=pos.nlargest(3).sum() / pos.sum() if len(pos) else np.nan,
                    leaders=" ".join(pos.nlargest(3).index),
                    all_four=(g[MET[:4]] > 0).all(axis=1).sum(),
                )
            )
    save("spread", pd.DataFrame(spread))
    qt = m.query("panel=='query'")
    assert (
        qt.events.eq(50).all()
        and qt.points.eq(64629).all()
        and qt.positives.eq(17320).all()
    )
    save("query", qt)
    effects = []
    for (s, method), g in qt.groupby(["seed", "method"]):
        v = g.set_index("tag")[MET]
        pairs = (
            PUB[:3]
            + [
                (a + "U", b + "U")
                for a, b in [
                    ("Relation", "Base"),
                    ("Generic", "Base"),
                    ("Relation", "Generic"),
                ]
            ]
            + [(a + "U", b) for a in OBJ for b in ("Z", a + "S")]
        )
        for a, b in pairs:
            effects.append(
                dict(seed=s, method=method, pair=a + "-" + b, **(v.loc[a] - v.loc[b]))
            )
        for a in ("Relation", "Generic"):
            effects.append(
                dict(
                    seed=s,
                    method=method,
                    pair=a + "US-BaseUS",
                    **(
                        v.loc[a + "U"]
                        - v.loc[a + "S"]
                        - v.loc["BaseU"]
                        + v.loc["BaseS"]
                    ),
                )
            )
    t = pd.DataFrame(effects)
    save("query_effects", t)
    save("query_summary", summarize(t, ["method", "pair"], MET))


def attribution(root, m):
    parts = join(root, "rank_parts")
    evt = join(root, "events")
    e = (
        evt.query("panel=='query'")
        .pivot(
            index=["seed", "tag", "start", "end", "length"],
            columns="method",
            values="rank",
        )
        .reset_index()
    )
    k = ["seed", "tag", "start", "end", "length"]
    a = parts.merge(e, on=k, validate="1:1")
    assert len(a) == 21 * 50 and len(a[["start", "end"]].drop_duplicates()) == 50
    for t in ["own", "joint"]:
        np.testing.assert_allclose(a.pop(t + "_x"), a[t + "_y"], atol=1e-10)
        a.rename(columns={t + "_y": t}, inplace=True)
    a["read"] = a.joint - a.own
    np.testing.assert_allclose(a["read"], a.normal_side + a.event_side, atol=1e-10)
    save("events", a)
    rows = []
    for (seed, tag), t in a.groupby(["seed", "tag"]):
        q = m[(m.panel == "query") & (m.tag == tag) & (m.seed == seed)].set_index(
            "method"
        )
        row = dict(
            seed=seed,
            tag=tag,
            own_AP=q.AP.own,
            joint_AP=q.AP.joint,
            read_AP=q.AP.joint - q.AP.own,
            read_tpr5=q.tpr5.joint - q.tpr5.own,
            lower=(t["read"] < 0).sum(),
            ties=(t["read"] == 0).sum(),
            higher=(t["read"] > 0).sum(),
        )
        for name in ("normal_side", "event_side", "read", "own", "joint", "official"):
            row[name + "_equal"] = t[name].mean()
            row[name + "_weighted"] = np.average(t[name], weights=t.length)
            if name in ["own", "joint", "official"]:
                np.testing.assert_allclose(
                    row[name + "_weighted"], q.ROC_AUC[name], atol=1e-10
                )
        rows.append(row)
    attrib = pd.DataFrame(rows)
    save("attribution", attrib)
    save("attribution_summary", summarize(attrib, ["tag"], list(attrib)[2:]))
    evt.sort_values(["panel", "task", "start", "seed", "tag", "method"]).to_csv(
        DOC / "all_events.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )


def build(root):
    DOC.mkdir(parents=True, exist_ok=True)
    index(root)
    m = join(root, "metrics")
    assert m.AP_ROC_check.max() < 1e-8 and len(m) == 3 * 277
    assert (
        (m.groupby(["panel", "task"])[["points", "positives"]].nunique() == 1)
        .all()
        .all()
    )
    save("metrics", m)
    if (root / "outlier.csv").exists():
        check = pd.read_csv(root / "outlier.csv")
        u = check.merge(
            m.query("panel=='public'"), on=["seed", "tag", "task"], validate="1:1"
        )
        assert len(u) == 9
        np.testing.assert_allclose(u.AP_x, u.AP_y, atol=1e-10)
        save("outlier", check)
    reference(m)
    contrasts(m)
    attribution(root, m)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
