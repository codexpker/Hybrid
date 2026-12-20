"""Public read-only audit. --derive also writes compact contrast tables."""

from pathlib import Path
import hashlib, json, sys
import pandas as pd
import numpy as np

SRC = Path(__file__).resolve().parent
OUT = SRC.parents[2] / "docs/experiments/tf_w14"
MEAN = "2026-27"


def sha(x):
    return hashlib.sha256(x).hexdigest()


def read(n):
    return json.loads((OUT / (n + ".json")).read_bytes())


def load(n):
    f = OUT / (n + ".csv")
    return pd.read_csv(
        f if f.exists() else f.with_suffix(".csv.gz"), float_precision="round_trip"
    )


def export(n, d):
    if "--derive" in sys.argv:
        d.to_csv(
            OUT / (n + ".csv"), index=False, float_format="%.16g", lineterminator="\n"
        )
    pd.testing.assert_frame_equal(
        d.reset_index(drop=True), load(n), check_dtype=False, atol=1e-11, rtol=1e-11
    )


def checked(x, ref, keys, values):
    df = x.groupby(keys)[values].mean().sort_index()
    v = ref.set_index(keys).sort_index()
    assert df.index.equals(v.index)
    np.testing.assert_allclose(df.to_numpy(), v[values].to_numpy(), atol=1e-11, rtol=0)


def hashes():
    for f, h in read("manifest").items():
        assert sha((OUT / f).read_bytes()) == h, f
    lock = read("lock")
    rev = read("padding")["change"]
    seal = read("seal")
    assert seal["lock"] == sha((OUT / "lock.json").read_bytes()) and read("complete")[
        "seal"
    ] == sha((OUT / "seal.json").read_bytes())
    for f, h in read("complete")["evaluation"].items():
        assert sha((SRC / f).read_bytes()) == h, f
    for f, h in lock["code"].items():
        x = (SRC / f).read_bytes()
        if f == "score.py":
            assert sha(x) == rev["current"]
            first = x.index(b"                size = 2048 // x.size(1)")
            stop = x.index(b"                for k, net in nets.items():", first)
            x = (
                x[:first]
                + b"                sample = x[: min(len(x), 2048 // x.size(1))]\n"
                + x[stop:]
            ).replace(b"net.legacy(sample)[:used]", b"net.legacy(sample)")
        assert sha(x) == h, f
    cost = load("cost")
    assert (
        cost[cost.task.isin(["actual", "weak", "diagnose", "mechanisms"])].start.min()
        >= read("complete")["stamp"]
    )
    assert set(cost.task) == {
        "actual",
        "weak",
        "diagnose",
        "mechanisms",
        "public",
        "replay",
        "full2025",
        "full2026",
        "full2027",
    }
    assert read("replay")["max_abs"] < 2e-5
    assert load("axes").n.sum() == 1253722 + 2652
    assert load("cuts").shape[0] == len(lock["names"]) * 3


def intervals():
    """Collapse only byte-identical repeated interval rows on public export."""
    import gzip

    m = read("manifest")
    if "export.json" in m:
        log = read("export")
    else:
        log = {}
    for name in (
        "real_interval.csv",
        "control_interval.csv.gz",
        "weak_interval.csv.gz",
    ):
        f = OUT / name
        data = f.read_bytes()
        if name.endswith(".gz"):
            data = gzip.decompress(data)
        lines = data.splitlines(keepends=True)
        kept = list(dict.fromkeys(lines))
        if name not in log:
            assert "--derive" in sys.argv
            counts = dict.fromkeys(kept, 0)
            for row in lines:
                counts[row] += 1
            assert max(counts.values()) == 2
            log[name] = dict(
                original=m[name], removed=len(lines) - len(kept), rows=len(kept) - 1
            )
            data = b"".join(kept)
            f.write_bytes(
                gzip.compress(data, mtime=0) if name.endswith(".gz") else data
            )
            m[name] = sha(f.read_bytes())
        else:
            assert len(lines) == len(kept) == log[name]["rows"] + 1
        df = load(name.split(".")[0])
        assert not df.duplicated(
            subset=[c for c in df if c not in ("low", "high", "valid", "delta")]
        ).any()
    if "export.json" not in m:
        out = OUT / "export.json"
        out.write_bytes(json.dumps(log, indent=2).encode() + b"\n")
        m[out.name] = sha(out.read_bytes())
        (OUT / "manifest.json").write_bytes(
            json.dumps(m, sort_keys=True, indent=2).encode() + b"\n"
        )
        hashes()


def main():
    hashes()
    intervals()
    a = load("real")
    keys = ["panel", "domain", "seed", "model"]
    metrics = [
        "AP",
        "ROC_AUC",
        "VUS_PR",
        "VUS_ROC",
        "source_fpr",
        "source_tpr",
        "fpr5",
        "tpr_at",
    ]
    units = load("real_files")
    checked(units, a, keys, metrics)
    old = pd.read_csv(OUT.parent / "tf_local_v13/overall.csv")
    for name, model in [("Z0.Old", "Z0"), ("F.Old", "Fixed.off")]:
        x = a[a.model == name].set_index(keys[:3]).sort_index()
        y = old[old.model == model].set_index(keys[:3]).sort_index()
        np.testing.assert_allclose(x[metrics], y[metrics], atol=1e-10, rtol=0)
    np.testing.assert_allclose(a.early + a.mid + a.late, a.AP, atol=1e-11, rtol=0)
    df = load("real_records")
    z = df[(df.model == "Z0.Old") & (df.seed == "2025")]
    assert z[z.panel == "public"].events.sum() == 462
    assert z[z.panel == "query"].points.sum() == 64629 + 439946
    for d, n in [("SMD", 28), ("SKAB", 33)]:
        assert z[z.domain == d].file.nunique() == n
    scored = load("axes")
    usable = z[z.panel == "public"]
    assert len(scored) == 67 and len(usable) == 64 and usable.points.sum() == 1253269
    assert set(scored.record) - set(usable.record) == {"sk_44", "sk_56", "sk_75"}
    assert scored.worst.max() == 0
    assert load("mass").notna().all().all()
    oracle = pd.read_csv(OUT.parent / "tf_frozen_1220/A_numpy.csv")
    assert oracle.inputs_equal.all() and oracle.stratum.nunique() == 6
    oracle = oracle.groupby("model", as_index=False)[
        ["positive", "negative", "auc", "tpr", "fpr"]
    ].mean()
    active = (
        load("control")
        .query("task=='v138' and direction=='both' and path=='raw'")
        .set_index("model")
    )
    for m, n in [("W", "Old"), ("W1", "Old1")]:
        np.testing.assert_allclose(
            oracle.set_index("model").loc[m, ["auc", "tpr", "fpr"]].astype(float),
            active.loc[n, ["auc", "tpr_at", "fpr5"]].astype(float),
            atol=2e-6,
            rtol=0,
        )
    export("ideal_reference", oracle.assign(source="tf_frozen_1220/A_numpy.csv"))
    tags = load("coverage")
    for s, n in [("normal", 5575), ("mixed", 6626)]:
        assert tags[(tags.subset == s) & (tags.profile == "eight")].used.sum() == n
    weak = load("weak_records")
    assert weak[weak.n < 20][["fpr", "tpr"]].isna().all().all()
    assert weak[weak.n == 1].cross.isna().all()
    good = weak[weak.n > 1]
    np.testing.assert_allclose(
        (good.auc * good.n - good.win) / (good.n - 1), good.cross, atol=1e-12
    )
    fields = ["auc", "cross", "tpr", "fpr", "source_tpr", "source_fpr", "tie", "win"]
    ks = ["domain", "subset", "profile", "direction", "model", "seed"]
    w = load("weak_summary")
    checked(
        weak.groupby(ks + ["file"], as_index=False)[fields].mean(),
        w[w.domain != "three"],
        ks,
        fields,
    )
    checked(
        w[w.domain.isin(["PSM", "SWAT", "SMD"])], w[w.domain == "three"], ks[1:], fields
    )
    s = load("precision")
    assert (
        s[(s.model == "Old") & (s.subset == "normal") & (s.domain == "SMD")].ties.sum()
        == 3303
    )
    h = w.query("subset=='normal' and profile=='eight' and direction=='both'")
    bank = h[h.seed.isin(["shared", MEAN])].set_index(["domain", "model"])
    for row in (
        pd.read_csv(OUT.parent / "tf_frozen_1220/B_injected.csv")
        .query(
            "subset=='normal' and level=='all' and direction=='both' and model in ['W','W1','Z0','Fixed.off'] and seed in ['shared','2026-27']"
        )
        .itertuples()
    ):
        n = {"W": "Old", "W1": "Old1", "Z0": "Z0.Old", "Fixed.off": "F.Old"}[row.model]
        np.testing.assert_allclose(
            bank.loc[(row.domain, n), "auc"], row.auc, atol=2e-6, rtol=0
        )
    effects = load("weak_interval").query(
        "subset=='normal' and profile=='eight' and contrast in ['D01-Old','Z0.D01-Old','F.D01-Old']"
    )
    for r in effects.itertuples():
        main = r.contrast.split("-")[0]
        delta = (
            bank.loc[(r.domain, main), r.metric]
            - bank.loc[(r.domain, main.replace("D01", "Old")), r.metric]
        )
        np.testing.assert_allclose(delta, r.delta, atol=1e-12)
    target = w[(w.subset == "normal") & (w.direction == "both")].copy()
    out = []
    for (d, pr, seed), g in target.groupby(["domain", "profile", "seed"]):
        g = g.set_index("model")
        for parent in ["", "local.", "F.", "Z0."]:
            if parent + "Old" not in g.index:
                continue
            x = g.loc[parent + "D01"]
            y = g.loc[parent + "Old"]
            out.append(
                dict(
                    domain=d,
                    profile=pr,
                    seed=seed,
                    model=parent + "D01",
                    cross=x.cross,
                    delta=x.cross - y.cross,
                    auc_delta=x.auc - y.auc,
                    extra_per1000=1000 * (x.tpr - y.tpr),
                    fpr_delta=x.fpr - y.fpr,
                    matched=bool(np.isfinite(x.fpr) and abs(x.fpr - y.fpr) < 1e-12),
                )
            )
    export("target_delta", pd.DataFrame(out))
    cols = ["domain", "model", "AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
    hist = pd.read_csv(OUT.parent / "tf_calibration_1219/comparison_public.csv")
    hist = hist[(hist.seed == MEAN) & hist.model.isin(["DN-Read", "TF"])]
    hist = hist[cols].assign(type="historical")
    z = a[(a.seed == MEAN) & (a.panel == "public")][cols].assign(type="matched")
    export("comparison", pd.concat([hist, z]).sort_values(["domain", "model"]))
    rec = []
    for (d, n), g in (
        load("file_delta")
        .query("panel=='public' and model in ['Z0.D01','F.D01']")
        .groupby(["domain", "model"])
    ):
        x = g.AP
        rec.append(
            dict(
                domain=d,
                model=n,
                n=len(x),
                wins=(x > 0).sum(),
                losses=(x < 0).sum(),
                mean=x.mean(),
                median=x.median(),
                drop_best=(x.sum() - x.max()) / (len(x) - 1) if len(x) > 1 else np.nan,
                worst=x.min(),
                worst_file=g.loc[x.idxmin(), "file"],
                best=x.max(),
                best_file=g.loc[x.idxmax(), "file"],
            )
        )
    export("units_delta", pd.DataFrame(rec))
    print(
        "PASS: seals, code, units, clocks, prior estimates, off-diagonal ranks and paired effects"
    )


if __name__ == "__main__":
    main()
