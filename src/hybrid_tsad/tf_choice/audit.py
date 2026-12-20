"""Portable verification of public aggregates and derivation of the decision tables."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
from .plan import C, D, F, L, REF, STATES, read, digest, cfg
from .effects import comparisons

R = Path("docs/experiments/tf_choice_v12")
MEAN = "2026-27"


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
    indep = read(R / "independent.json")
    assert indep["dense"] == 8
    assert all(
        len(v) == 35 and max(x["error"] for x in v) < 2e-5
        for v in indep["checks"].values()
    )
    for name, sha in index["files"].items():
        assert digest(R / name) == sha, name
    assert read(R / "registration.json")["config"] == cfg()
    assert digest(R / "registration.json") == index["registration"]
    for f in ("real", "independent", "controlled", "attribution"):
        assert read(R / (f + ".json"))["seal"] == index["seal"]
    receipt = read(R / "receipts.json")
    assert (
        sum(x["completed"] for x in receipt) == 14400
        and len({x["sha"] for x in receipt}) == 12
    )
    z = table("trace")
    assert (
        len(z) == 14400 and z.groupby(["seed", "model"]).step.nunique().eq(1200).all()
    )
    np.testing.assert_allclose(
        z.total, z.direct + z.pref * z.model.str.endswith(".Pair"), atol=1e-6
    )
    assert table("shards").native.max() < 2e-5 and table("shards").edge.max() < 2e-5
    assert len(table("weights")) == 12 and len(table("shards")) == 978
    assert table("history_check").select_dtypes("number").max().max() < 2e-4
    for name, n in [("public", 48), ("query", 24)]:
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
    old = R.parent / "tf_adaptive_v11"
    modelmap = {n: n for n in REF}
    public = a[a.panel == "public"]
    ref = table("overall", old)
    for name in REF:

        def compare(frame):
            return (
                frame[frame.model.eq(name)]
                .set_index(["panel", "seed", "domain"])
                .sort_index()[metrics]
            )

        y = compare(ref)
        close(compare(a).loc[y.index], y)
    control = table("mechanisms")
    fields = ["auc", "tpr_at", "fpr5", "source_fpr", "source_tpr", "both_correct"]
    means(control, ["task", "direction", "path", "model"], fields)
    weak = control[
        control.task.str.match("^(v12|fresh|historical|confirm|new)")
        & control.path.eq("raw")
    ].copy()
    for name, refname in [("C", C), ("L", L)]:
        groups = ["seed", "task", "direction"]
        b = weak[weak.model.eq(refname)][groups + ["fpr5", "tpr_at"]].rename(
            columns={"fpr5": "fpr_" + name, "tpr_at": "tpr_" + name}
        )
        weak = weak.merge(b, on=groups, validate="many_to_one")
        weak["extra_per_1000_" + name] = 1000 * (weak.tpr_at - weak["tpr_" + name])
        weak["same_fpr_" + name] = (weak.fpr5 - weak["fpr_" + name]).abs() < 1e-12
    derive("weak_alerts", weak)
    transfer()
    for task in ("v128", "timing_v12"):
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
    weak = weak[weak.task.str.startswith("v12")]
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
        for m in wide.columns:
            item = dict(
                seed=seed,
                domain=domain,
                model=m,
                AP=z[m],
                vs_C=z[m] - z[C],
                vs_Z0=z[m] - z.Z0,
                vs_D=z[m] - z[D],
            )
            for col in ("eo", "ej", "DN-Read", "TF", F, L):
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
        "base artifacts, 12 trajectories, 14400 steps, 48 public + 24 query rows and 462 events per state and seed",
    )


def transfer():
    for name, groups in [
        ("real_pairs", ["domain"]),
        ("control_pairs", ["task", "direction"]),
    ]:
        x = table(name)
        assert x.blocked_hit.sum() == 0 and (x.blocked <= x.wrong).all()
        cols = ["both", "F_only", "L_only", "wrong", "tie"]
        close(x[cols].sum(axis=1), x.n)
        totals = x.groupby(["seed"] + groups, as_index=False).sum(numeric_only=True)
        if name == "real_pairs":
            totals = x.copy()
        for key in cols:
            for prefix in ["hit_", "direct_", "qsum_", "qdirect_"]:
                totals[prefix + key] /= totals[key].replace(0, np.nan)
        for key in cols + ["blocked", "edge_tie", "hit", "direct", "hit_ties"]:
            totals[key] /= totals.n
        if name == "real_pairs":
            totals = (
                totals.groupby(["seed", "domain", "file"], as_index=False)
                .mean(numeric_only=True)
                .groupby(["seed", "domain"], as_index=False)
                .mean(numeric_only=True)
            )
        totals = totals.drop(
            columns=["n", "population", "ordinal", "stratum", "bank", "blocked_hit"],
            errors="ignore",
        )
        avg = (
            totals[totals.seed.isin(["2026", "2027"])]
            .groupby(groups, as_index=False)
            .mean(numeric_only=True)
            .assign(seed=MEAN)
        )
        derive(name + "_rates", pd.concat([totals, avg], ignore_index=True))


if __name__ == "__main__":
    main()
