"""Build axis-separated comparison sheets from public archives only."""

from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np
from .core import avg, MEAN

D = Path(__file__).resolve().parents[3] / "docs/experiments"
OUT = D / "tf_calibration_1219"
L = "lag_masked/"
HISTORY = L + "range_restoration/innovation_read/"
A = HISTORY + "clean_read_ablation/"
E = L + "external_comparison/"
G = HISTORY + "preserved_own_read/"
T = "tf_pool_1218/"
V = "tf_mixed_1218/"
N = OUT.name + "/"
M = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
meta = {}


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(f):
    p = D / (f + ".csv")
    meta[f + ".csv"] = digest(p)
    return pd.read_csv(p, dtype={"seed": str}, float_precision="round_trip")


def save(f, a):
    p = OUT / (f + ".csv")
    a.to_csv(p, index=False, float_format="%.12g", lineterminator="\n")
    meta[OUT.name + "/" + p.name] = digest(p)


def external(axis):
    a = read(A + "external_registry")
    a = a[~a.method.isin(["Historical raw reader", "MMA"])].copy()
    a["origin"] = A + "external_registry.csv"
    a["units"] = a.seed
    b = read(E + "supplemental_entity")
    b = b[(b.panel == "query") & (b.task != "SWAT") & (b["mode"] != "F")].copy()
    b["origin"] = E + "supplemental_entity.csv"
    b["units"] = b.seed_scope
    b["domain"] = np.where(b.task == "PSM", "PSM", "SMD")
    b["axis"] = "QUERY"
    b["setting"] = b["mode"]
    b["release"] = b.timing
    x = pd.concat([a, b])
    rows = []
    for (panel, d, k, mode, seed), g in x.groupby(
        ["axis", "domain", "method", "setting", "seed"]
    ):
        reg = (
            axis
            if panel != "CATCH intersection"
            else read(A + "axes")
            .query("axis=='CATCH intersection'")
            .assign(panel="intersection")
        )
        t = reg[
            reg.panel
            == {
                "QUERY": "query",
                "Public": "public",
                "CATCH intersection": "intersection",
            }[panel]
        ].set_index("task")
        assert len(g) == g.task.nunique() == (28 if d == "SMD" else 1)
        for col in ("start", "stop", "positives"):
            np.testing.assert_array_equal(g[col], t.loc[g.task, col])
        desc = {
            z: " | ".join(sorted(g[z].astype(str).unique()))
            for z in ["permission", "context", "release", "units", "origin"]
        }
        rows.append(
            dict(
                axis=panel,
                domain=d,
                method=k,
                mode=mode,
                seed=seed,
                entities=len(g),
                **desc,
                **g[M].mean(),
            )
        )
    r = pd.DataFrame(rows)
    g = r[r.method.str.startswith("LEFT +") & r.seed.isin(["2026", "2027"])]
    assert len(g) == 2
    r = pd.concat(
        [r, pd.DataFrame([{**g.iloc[0].to_dict(), **g[M].mean(), "seed": MEAN}])]
    )
    p = read(E + "normal_query_reference").query("domain=='SMD'").iloc[0]
    extra = dict(
        axis="QUERY",
        domain="SMD",
        method="PCA",
        mode=p["mode"],
        seed="deterministic",
        entities=28,
        permission=p.training,
        context=p.context,
        release=p.availability,
        units=p.seed_scope,
        origin=E + "normal_query_reference.csv",
        **p[M],
    )
    r = pd.concat([r, pd.DataFrame([extra])])
    save("external", r)


def produce():
    axis = read(E + "axis_registry")
    a = read(T + "panels").query("seed=='2026' and domain!='SKAB'")
    for n, w in [
        ("public", a),
        ("query", read(N + "units").query("seed=='2026' and arm=='Z'")),
    ]:
        sub = (
            axis[(axis.panel == n) & axis.task.isin(w.file)]
            .set_index("task")
            .loc[w.file]
        )
        if n == "public":
            np.testing.assert_array_equal(w[["start", "end"]], sub[["start", "stop"]])
        else:
            lock = json.loads((OUT / "lock.json").read_text())
            assert all(
                [r.start, r.stop] == [lock["devices"][i][k] for k in ("start", "end")]
                for i, r in sub.iterrows()
            )
            np.testing.assert_array_equal(
                w[["points", "positives"]], sub[["points", "positives"]]
            )
    external(axis)
    labels = {
        "G-M0": "Time-Generic",
        "DN-Read": "DN-Read",
        "T0.raw": "TF",
        "B3": "B3-Z",
    }
    g = read(G + "by_file").query("arm in ['G-M0','DN-Read']")
    old = g.groupby(["seed", "domain", "panel", "arm"], as_index=False)[M].mean()
    public = []
    query = []

    def add(out, v, key, arm, permission, ref):
        v = v[v.seed != MEAN].copy()
        v["model"] = v[key].replace(labels) if not arm else arm + v[key]
        v["access"] = permission
        v["origin"] = ref + ".csv"
        out.append(v[["seed", "domain", "model", "access", "origin", *M]])

    source = "source only, historical fixed units"
    add(public, old[old.panel == "public"], "arm", "", source, G + "by_file")
    add(
        public,
        read(T + "metrics").query("model in ['T0.raw','B0','B2','B3']"),
        "model",
        "",
        source,
        T + "metrics",
    )
    add(query, read(N + "original"), "model", "", source, N + "original")
    for k, method, base in [
        ("time_adapt", "Time-Generic", "S"),
        ("dn_read_adapt", "DN-Read", "Z"),
    ]:
        f = HISTORY + k + "/by_seed"
        h = read(f).rename(columns={"stage": "arm"})
        o = old[(old.panel == "query") & (old.arm.map(labels) == method)]

        def ordered(v):
            return v.sort_values(["seed", "domain"])[M]

        np.testing.assert_allclose(ordered(o), ordered(h[h.arm == base]), atol=1e-7)
        for arm, v in h.groupby("arm"):
            add(
                query,
                v,
                "arm",
                method + "-",
                source if arm != "U" else "mixed continuation",
                f,
            )
    for k, v in (
        read(V + "main").query("domain in ['PSM','SMD'] and arm!='Z'").groupby("arm")
    ):
        add(
            query,
            v,
            "arm",
            "V7-",
            "mixed proxy fit" if k == "U" else "source proxy fit",
            V + "main",
        )
    for k, v in read(N + "main").query("arm!='V7-U'").groupby("arm"):
        add(
            query,
            v,
            "arm",
            "B3-" if k == "Z" else "V8-",
            source
            if k == "Z"
            else "mixed statistics"
            if k.startswith("U")
            else "source statistics",
            N + "main",
        )
    for name, rows in [("public", public), ("query", query)]:
        out = avg(pd.concat(rows), ["domain", "model", "access", "origin"])
        assert not out.duplicated(["seed", "model", "domain"]).any()
        save("comparison_" + name, out)
    controls = []

    def ctrl(v, ref):
        controls.append(
            v[v.seed != MEAN].assign(origin=ref + ".csv")[
                ["seed", "model", "task", "direction", "auc", "ap", "origin"]
            ]
        )

    v = (
        read(G + "mechanism_seed")
        .query(
            "level=='system' and task in ['timing','weak'] and comparison in ['G-M0','DN-Read']"
        )
        .copy()
    )
    v["model"] = v.comparison.map(labels)
    v["task"] = v.task.replace({"weak": "historical8"})
    ctrl(v, G + "mechanism_seed")
    v = (
        read(T + "mechanisms")
        .query(
            "level=='system' and model in ['T0.raw','B2','B3'] and task in ['confirm6','confirm8','confirm12','historical8','timing','step']"
        )
        .copy()
    )
    v["model"] = v.model.replace(labels)
    v["direction"] = v.direction.replace({"legal_step_both": "both"})
    ctrl(v, T + "mechanisms")
    for f, key, arms, prefix in [
        (V + "mechanisms", "arm", ["S", "S-extra", "PSM-U", "SMD-U"], "V7-"),
        (N + "mechanisms", "mapping", ["PSM", "SMD-mean"], "V8-"),
    ]:
        v = read(f)
        v = v[v[key].isin(arms) & (v.noise == "both")].copy()
        v["model"] = prefix + v[key]
        ctrl(v, f)
    save(
        "comparison_control",
        avg(pd.concat(controls), ["model", "task", "direction", "origin"]),
    )
    (OUT / "comparison.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    produce()
