"""Portable verification and derived tables using public aggregates only."""

from pathlib import Path
import gzip
import sys
import pandas as pd
import numpy as np
from .plan import PARENTS, manifest, read, verify, sha, digest
from .effects import full

ROOT = Path("docs/experiments/tf_five_1219")
OLD = ROOT.parent / "tf_calibration_1219"
MEAN = "2026-27"


def table(name):
    path = ROOT / (name + ".csv")
    if not path.exists():
        path = path.with_suffix(".csv.gz")
    return pd.read_csv(path, dtype={"seed": str}, float_precision="round_trip")


def save(name, rows):
    path = ROOT / (name + ".csv")
    data = (
        pd.DataFrame(rows)
        .to_csv(index=False, float_format="%.12g", lineterminator="\n")
        .encode()
    )
    if "--derive" in sys.argv:
        path.write_bytes(data)
    assert path.read_bytes().replace(b"\r\n", b"\n") == data, path


def main():
    idx = read(ROOT / "index.json")
    for name, stamp in idx["files"].items():
        p = ROOT / name
        if p.exists():
            if digest(p) != stamp:
                assert sha(p.read_bytes().replace(b"\r\n", b"\n")) == stamp, p
        else:
            assert (
                sha(gzip.decompress(p.with_suffix(".csv.gz").read_bytes())) == stamp
            ), p
    assert read(ROOT / "registration.json")["plan"] == manifest()
    for phase in ("v9", "v10"):
        items = read(ROOT / f"{phase}_receipts.json")
        verify(phase, items)
        for t in items:
            assert (
                t["steps"] == t["completed"]
                and t["reloaded"]
                and t["snapshots"][str(t["steps"])]["norm"] > 0
            )
            assert all(
                r["frozen"] == t["identity"]["frozen"] for r in t["snapshots"].values()
            )
            if phase == "v10":
                assert t["snapshots"]["2000"]["maximum"] > 0
    q = table("query")
    verify("query", q.astype({"seed": int}).to_dict("records"))
    assert len(table("weights").model.unique()) == 60
    assert len(table("relation")) == 420
    assert len(table("identity")) == 15 and table("updates").steps.sum() == 109200
    assert table("reload").maximum.max() < 0.002 and table("shards").seam.max() < 2e-5
    assert table("isolation").extra.sum() == 2652 and table("isolation").gap.min() > 0
    assert len(table("banks")) == 3 * (67 + 29)
    assert table("slots").groupby("arm").slots.sum().eq(32000).all()
    assert len(table("public")) == 80
    s = table("overall")
    ev = table("events")
    v = ev[(ev.panel == "public") & (ev.model == "Z0.Z")]
    assert v.groupby("seed").size().eq(462).all()
    assert v[v.domain == "PSM"].groupby("seed").size().eq(71).all()
    assert v[v.domain == "SWAT"].groupby("seed").size().eq(35).all()
    group = ["seed", "panel", "domain", "model"]
    np.testing.assert_allclose(
        ev.groupby(group).ap.sum().sort_index(),
        s[s.seed != MEAN].set_index(group).AP.sort_index(),
        atol=1e-10,
        rtol=0,
    )
    hist = []
    for axis in ("public", "query"):
        x = pd.read_csv(OLD / f"comparison_{axis}.csv", dtype={"seed": str})
        for (seed, d), g in s[s.panel == axis].groupby(["seed", "domain"]):
            p = g.set_index("model").AP
            b = x[(x.seed == seed) & (x.domain == d)].set_index("model").AP
            np.testing.assert_allclose(p["Z0.Z"], b["B3-Z"], atol=2e-6, rtol=0)
            tf = b.get("TF", np.nan)
            dn = b["DN-Read" if axis == "public" else "DN-Read-Z"]
            for h in PARENTS:
                for a in ["Z"] if axis == "public" else ["Z", "S", d + "-U"]:
                    m = h + "." + a
                    score = p[m]
                    hist.append(
                        dict(
                            panel=axis,
                            seed=seed,
                            domain=d,
                            model=m,
                            AP=score,
                            DN=dn,
                            TF=tf,
                            Z0=p["Z0.Z"],
                            vs_DN=score - dn,
                            vs_TF=score - tf,
                            vs_Z0=score - p["Z0.Z"],
                            from_TF=(score - tf) / (dn - tf) if dn > tf else np.nan,
                            from_Z0=(score - p["Z0.Z"]) / (dn - p["Z0.Z"])
                            if dn > p["Z0.Z"]
                            else np.nan,
                        )
                    )
    save("history", hist)
    effect = table("real_effect")
    trials = []
    factors = []
    split = []
    for (k, d), g in s[s.panel == "query"].groupby(["seed", "domain"]):
        x = g.set_index("model").AP
        grid = {
            a: {
                m: x[m + "." + (d + "-U" if a == "U" else a)]
                for m in (*PARENTS, "off.B", "off.D")
            }
            for a in "ZSU"
        }
        info, fac, pairs = full(grid)
        for p, r in info.items():
            key = dict(domain=d, seed=k, parent=p)
            trials.append(dict(**key, **{a: grid[a][p] for a in grid}, **r))
        for name in fac["Z"]:
            row = dict(domain=d, seed=k, effect=name)
            for a in fac:
                actual = effect[
                    (effect.seed == k)
                    & (effect.domain == d)
                    & (effect.metric == "AP")
                    & (effect.panel == a)
                    & (effect.effect == name)
                ]
                assert (
                    len(actual) == 1
                    and abs(actual.value.iloc[0] - fac[a][name]) < 1e-10
                )
                row[a] = fac[a][name]
            factors.append(row)
        for a, splits in pairs.items():
            for pair, r in splits.items():
                split.append(dict(domain=d, seed=k, panel=a, pair=pair, **r))
    save("trials", trials)
    save("factorial", factors)
    save("switch", split)
    m = table("mechanisms")
    c = table("coverage")
    u = pd.DataFrame(trials)
    r = []
    for p in PARENTS:
        both = u[(u.parent == p) & (u.seed == MEAN)]
        row = dict(
            parent=p,
            U=both.U.mean(),
            delta=both.delta.mean(),
            gamma=both.gamma.mean(),
            wins=c[
                (c.seed == MEAN) & (c.domain == "SMD") & (c.contrast == "U-Z/" + p)
            ].wins.item(),
        )
        for d in ("PSM", "SMD"):
            b = u[(u.seed.isin(["2026", "2027"])) & (u.parent == p) & (u.domain == d)]
            row[d + "_min"] = b[["delta", "gamma"]].min().min()

            def val(a, t, direction="both"):
                return m[
                    (m.seed == MEAN)
                    & (m.path == "raw")
                    & (m.model == p + "." + a)
                    & (m.task == t)
                    & (m.direction == direction)
                ].auc.item()

            a = d + "-U"
            for t in ("timing_new", "timing_old", "new8", "confirm8"):
                row[d + "_" + t] = val(a, t) - val("Z", t)
            for t in ("hEL", "hLE"):
                row[d + "_" + t] = val(a, "timing_new", t)
        row["pass"] = (
            row["gamma"] >= 0.005
            and row["wins"] >= 15
            and all(
                row[d + "_min"] > 0
                and row[d + "_timing_new"] >= -0.01
                and row[d + "_new8"] >= -0.002
                and min(row[d + "_hEL"], row[d + "_hLE"]) >= 0.88
                for d in ("PSM", "SMD")
            )
        )
        r.append(row)
    save("retention", r)
    # Leave out only the single longest event across SKAB. Its file has no
    # remaining positives. Report the 32-file sensitivity separately.
    largest = v[v.domain == "SKAB"].sort_values("length").iloc[-1]
    assert largest.file == "other/10.csv" and largest.length == 586
    units = table("units")
    z = units[(units.domain == "SKAB") & (units.file == largest.file)]
    assert z.positives.eq(largest.length).all()
    changes = (
        units[(units.domain == "SKAB") & (units.file != largest.file)]
        .groupby(["seed", "model"])
        .AP.agg(["size", "mean"])
        .reset_index()
    )
    assert changes["size"].eq(32).all()
    save("skab_without", changes)
    if "device_gradient.csv" in idx["files"]:
        attribution = table("device_gradient")
        grouped = attribution.groupby(["parent", "seed", "arm"])
        for col in ["norm_share", "projection"]:
            np.testing.assert_allclose(grouped[col].sum(), 1, atol=1e-9, rtol=0)
        assert len(attribution) == 840 and grouped.n.sum().eq(32000).all()
    dev = table("dev")
    dev["model"] = dev.parent + ".Z"
    subset = (
        s[(s.panel == "public") & (s.seed != MEAN)]
        .pivot(index=["seed", "model"], columns="domain", values="AP")
        .reset_index()
    )
    out = dev[["seed", "model", "G", "Wdev", "Tdev"]].merge(
        subset, on=["seed", "model"]
    )
    assert len(out) == 15
    save("dev_comparison", out)
    terms = table("gradient").merge(table("updates")[["run", "ratio"]], on="run")
    terms = terms[terms.stage == "v10"]
    terms = terms.groupby("run", as_index=False)[
        ["first_norm", "second_norm", "ratio", "cosine", "negative"]
    ].mean()
    terms["relative"] = terms.second_norm * terms.ratio / terms.first_norm
    save("gradient_ratio", terms)
    print(
        "Verified",
        len(idx["files"]),
        "artifacts, 57 optimization jobs, 60 states, 90 QUERY rows, AP contributions and identities.",
    )


if __name__ == "__main__":
    main()
