"""Portable verification of public aggregates and derivation of the decision tables."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
from .plan import C, D, STATES, read, digest, cfg
from .effects import comparisons

R = Path("docs/experiments/tf_adaptive_v11")
MEAN = "2026-27"
A = "Adaptive.off"
G = "Global.off"


def table(name, root=R):
    p = root / (name + ".csv")
    if not p.exists():
        p = p.with_suffix(".csv.gz")
    return pd.read_csv(p, dtype={"seed": str}, float_precision="round_trip")


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10, equal_nan=True)


def derive(name, data):
    path = R / (name + ".csv")
    df = pd.DataFrame(data).reset_index(drop=True)
    df.columns.name = None
    if "--derive" in sys.argv:
        df.to_csv(path, index=False, float_format="%.17g")
    else:
        expected = table(name)
        pd.testing.assert_frame_equal(
            expected, df, check_dtype=False, check_exact=False, rtol=0, atol=1e-10
        )


def means(df, keys, metrics):
    x = df[df.seed.isin(["2026", "2027"])].groupby(keys)[metrics].mean().sort_index()
    y = df[df.seed == MEAN].set_index(keys)[metrics].sort_index()
    assert x.index.equals(y.index)
    close(x.values, y.values)


def main():
    index = read(R / "index.json")
    assert read(R / "postcheck.json")["index"] == digest(R / "index.json")
    checks = read(R / "verification.json")
    assert sum(r["dense_VUS_draws"] for r in checks.values()) == 8
    assert all(
        r["seal"] == index["seal"]
        and max(r["max_abs"].values()) < 1e-4
        and r["mask_nan_identical"]
        for r in checks.values()
    )
    for name, sha in index["files"].items():
        assert digest(R / name) == sha, name
    assert read(R / "registration.json")["config"] == cfg()
    assert digest(R / "registration.json") == index["registration"]
    for f in ("real", "independent", "controlled", "attribution"):
        assert read(R / (f + ".json"))["seal"] == index["seal"]
    receipt = read(R / "receipts.json")
    assert (
        sum(x["completed"] for x in receipt) == 61200
        and len({x["sha"] for x in receipt}) == 51
    )
    for n, count in [("H0", 6), ("H1", 45)]:
        z = table("trace_" + n)
        assert (
            len(z) == 1200 * count
            and z.groupby(["seed", "model"]).step.nunique().eq(1200).all()
        )
    assert len(table("weights")) == 60 and len(table("shards")) == 978
    assert table("history_check").select_dtypes("number").max().max() < 2e-4
    for name, n in [("public", 240), ("query", 120)]:
        z = table(name)
        assert (
            len(z) == n
            and set(z.model) == set(STATES)
            and not z.duplicated(["seed", "domain", "model"]).any()
        )
    a = table("overall")
    metrics = [
        "AP",
        "VUS_PR",
        "VUS_ROC",
        "ROC_AUC",
        "fpr5",
        "tpr_at",
        "source_fpr",
        "source_tpr",
    ]
    means(a, ["panel", "domain", "model"], metrics)
    u = table("units")
    keys = ["panel", "seed", "domain", "model"]
    x = u.groupby(keys)[metrics].mean().sort_index()
    close(x, a.set_index(keys).sort_index()[metrics])
    ev = table("events")
    summ = ev.groupby(keys).ap.sum().sort_index()
    close(summ, a[a.seed != MEAN].set_index(keys).sort_index().AP)
    e = ev[ev.panel == "public"].copy()
    assert e.groupby(["seed", "model"]).size().eq(462).all()
    close(e.ap, e.early + e.mid + e.late)
    old = R.parent / "tf_five_1219"
    modelmap = {"Z0": "Z0.Z", C: "C.Z", D: "D.Z", "eo": "own", "ej": "joint.C.Z"}
    public = a[a.panel == "public"]
    ref = table("overall", old)
    for name, r in modelmap.items():

        def side(z, m):
            return z[(z.panel == "public") & (z.model == m)].sort_values(
                ["seed", "domain"]
            )[metrics]

        close(side(public, name), side(ref, r))
    control = table("mechanisms")
    cols = ["task", "direction", "path", "model"]
    fields = ["auc", "tpr_at", "fpr5", "source_fpr", "source_tpr", "both_correct"]
    means(control, cols, fields)
    weak = control[
        control.task.str.match(r"^(fresh|confirm|historical|new)")
        & (control.path == "raw")
    ].copy()
    refcols = ["seed", "task", "direction"]
    baseline = weak[weak.model == C][refcols + ["fpr5", "tpr_at"]].rename(
        columns={"fpr5": "FPR_C", "tpr_at": "TPR_C"}
    )
    weak = weak.merge(baseline, on=refcols, validate="many_to_one")
    weak["same_FPR"] = abs(weak.fpr5 - weak.FPR_C) < 1e-12
    weak["extra_per_1000"] = 1000 * (weak.tpr_at - weak.TPR_C)
    derive(
        "weak_alerts",
        weak[
            refcols
            + [
                "model",
                "auc",
                "fpr5",
                "tpr_at",
                "FPR_C",
                "TPR_C",
                "same_FPR",
                "extra_per_1000",
                "source_fpr",
                "source_tpr",
            ]
        ],
    )
    agg = table("contributions")
    sub = agg[
        (agg.seed != "2025")
        & agg.phase.isin(
            ["normal", "high_C", "onset", "middle", "after192", "recovery", "fault"]
        )
    ]
    group = ["seed", "domain", "phase"]
    val = [
        "a.p",
        "a.O",
        "a.J",
        "a.V",
        "part.p",
        "part.O",
        "part.J",
        "part.V",
        "delta.Adaptive.11",
        C,
        A,
        "Adaptive.11",
    ]
    cols = sub[group].copy()
    cols[val] = sub[val].mul(sub.n, axis=0)
    g = cols.groupby(group).sum()
    sizes = sub.groupby(group).n.sum()
    out = (
        g.div(sizes, axis=0)
        .assign(n=sizes)
        .groupby(["domain", "phase"])
        .mean()
        .reset_index()
    )
    derive("phase_means", out)
    for task in ("fresh8", "timing_fresh"):
        ctl = table("control_effect")
        eff = ctl[
            (ctl.task == task)
            & (ctl.direction == "both")
            & ctl.metric.isin(["auc", "tpr_at"])
        ].set_index(["seed", "metric", "effect"])
        for k, g in control[
            (control.task == task)
            & control.direction.eq("both")
            & control.path.eq("raw")
        ].groupby("seed"):
            for metric in ["auc", "tpr_at"]:
                for name, value in comparisons(g.set_index("model")[metric].to_dict()):
                    close(eff.loc[(k, metric, name), "value"], value)
    ref = table("mechanisms", old)
    for name, r in modelmap.items():
        x = control[(control.path == "raw") & (control.model == name)]
        y = ref[(ref.path == "raw") & (ref.model == r)]
        key = ["seed", "task", "direction"]
        close(
            x.set_index(key)
            .sort_index()
            .loc[y.set_index(key).sort_index().index, fields],
            y.set_index(key).sort_index()[fields],
        )
    weak = table("strata")
    weak = weak[weak.task.str.startswith("fresh")]
    assert (weak.fpr5 * 2048 <= 102 + 1e-7).all()
    wide = public.pivot(index=["seed", "domain"], columns="model", values="AP")
    hist = table("comparison_public", R.parent / "tf_calibration_1219")
    for h in ["DN-Read", "TF"]:
        wide[h] = hist[hist.model == h].set_index(["seed", "domain"]).AP
    assert not wide.isna().any().any()
    main = wide.loc[(slice(None), ["SMD", "SKAB"]), :].groupby(level=0).mean()
    main["domain"] = "focus"
    wide = pd.concat(
        [wide, main.reset_index().set_index(["seed", "domain"])]
    ).sort_index()
    results = []
    for (seed, domain), z in wide.iterrows():
        for m in [*STATES, "Z0", "eo", "ej", "TF", "DN-Read", "V8", "linear"]:
            item = dict(
                seed=seed,
                domain=domain,
                model=m,
                AP=z[m],
                vs_C=z[m] - z[C],
                vs_Z0=z[m] - z.Z0,
                vs_D=z[m] - z[D],
            )
            for col in ("eo", "ej", "DN-Read", "TF"):
                item["vs_" + col] = z[m] - z[col]
                item["recover_" + col] = (
                    (z[m] - z[C]) / (z[col] - z[C]) if z[col] > z[C] else np.nan
                )
            results.append(item)
    derive("benchmarks", results)
    effects = table("real_effect")
    effect = effects[(effects.panel == "public") & (effects.metric == "AP")].set_index(
        ["seed", "domain", "effect"]
    )
    for (k, d), v in wide.iterrows():
        for name, x in comparisons(v.to_dict()):
            close(effect.loc[(k, d, name), "value"], x)
    sub = u[(u.panel == "public") & u.domain.isin(["SMD", "SKAB"])]
    w = sub.pivot(index=["domain", "file", "seed"], columns="model", values="AP")
    pairs = []
    for (d, f, k), v in w.iterrows():
        for n, x in dict(comparisons(v.to_dict())).items():
            pairs.append(dict(seed=k, domain=d, file=f, effect=n, delta=x))
    delta = pd.DataFrame(pairs)
    coverage = []
    for (d, t), z in delta.groupby(["domain", "effect"]):
        b = z.pivot(index="file", columns="seed", values="delta")
        r = b[MEAN]
        coverage.append(
            dict(
                domain=d,
                effect=t,
                n=len(r),
                mean=r.mean(),
                wins=(r > 0).sum(),
                ties=(r == 0).sum(),
                losses=(r < 0).sum(),
                median=r.median(),
                both=((b["2026"] > 0) & (b["2027"] > 0)).sum(),
                best=r.idxmax(),
                drop_best=(r.sum() - r.max()) / (len(r) - 1),
                worst=r.idxmin(),
            )
        )
    derive("unit_delta", delta)
    derive("coverage", coverage)
    derive("unit_AP", w.reset_index())
    protection = []
    for (d, k), z in w.groupby(level=[0, 2]):
        for m in STATES:
            protection.append(
                dict(
                    domain=d,
                    seed=k,
                    model=m,
                    n=len(z),
                    below_both=((z[m] < z.eo) & (z[m] < z.ej)).sum(),
                )
            )
    derive("below", protection)
    e["group"] = np.where(
        e.domain.isin(["PSM", "SWAT"]), np.where(e.major, "longest", "others"), e.bucket
    )
    g = e.groupby(["seed", "domain", "model", "group"])
    a = (
        g[
            [
                "rank",
                "onset",
                "sustain",
                "after192",
                "recovery",
                "recovery_fpr",
                "hit",
                "on_hit",
                "late_hit",
            ]
        ]
        .mean()
        .join(g[["ap", "early", "mid", "late"]].sum())
        .join(g.size().rename("n"))
        .reset_index()
    )
    b = (
        a[a.seed != "2025"]
        .groupby(["domain", "model", "group"], as_index=False)
        .mean(numeric_only=True)
        .assign(seed=MEAN)
    )
    derive("event_groups", pd.concat([a, b], ignore_index=True))
    print(
        "Verified",
        len(index["files"]),
        "base artifacts and derived tables, 51 runs, 61200 steps, 60 states, public 240, QUERY 120, 462 events per seed/state",
    )


if __name__ == "__main__":
    main()
