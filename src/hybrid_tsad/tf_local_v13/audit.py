"""Portable verification of public aggregates and derivation of the decision tables."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .effects import comparisons
from .plan import ALL, REF, SEEDS, STATES, C, F, L, T, V, cfg, digest, read

R = Path("docs/experiments/tf_local_v13")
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
        len(v) == 42 and max(x["error"] for x in v) < 2e-5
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
        sum(x["completed"] for x in receipt) == 18000
        and len({x["sha"] for x in receipt}) == 15
    )
    z = table("trace")
    assert (
        len(z) == 18000 and z.groupby(["seed", "model"]).step.nunique().eq(1200).all()
    )
    np.testing.assert_allclose(
        z.total, z.direct + z.keep * ~z.model.str.endswith(".Direct"), atol=1e-6
    )
    assert table("shards").native.max() < 2e-5 and table("shards").edge.max() < 2e-5
    assert len(table("weights")) == 15 and len(table("shards")) == 978
    assert table("history_check").select_dtypes("number").max().max() < 2e-4
    for name, n in [("public", 60), ("query", 30)]:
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
    old = R.parent / "tf_choice_v12"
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
        control.task.str.match("^(v13|v12|fresh|historical|confirm|new)")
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
    transfer(e, public, control)
    for task in ("v138", "timing_v13"):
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
    weak = weak[weak.task.str.startswith("v13")]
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
                vs_V12=z[m] - z[V],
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
        "base artifacts, 15 trajectories, 18000 steps, 60 public + 30 query rows and 462 events per state and seed",
    )


def add_mean(df, keys):
    b = (
        df[df.seed.isin(["2026", "2027"])]
        .groupby(keys, as_index=False)
        .mean(numeric_only=True)
        .assign(seed=MEAN)
    )
    return pd.concat([df, b], ignore_index=True)


def domain_means(x, fields, keys, focus=False):
    g = ["seed", "domain", *keys]
    u = x.groupby([*g, "file"])[fields].mean().groupby(level=g).mean().reset_index()
    if focus:
        b = (
            u[u.domain.isin(["SMD", "SKAB"])]
            .groupby(["seed", *keys], as_index=False)[fields]
            .mean()
            .assign(domain="focus")
        )
        u = pd.concat([u, b], ignore_index=True)
    return add_mean(u, g[1:])


def transfer(e, public, control):
    for m in ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "source_tpr", "source_fpr"]:
        tab = public.pivot(index=["seed", "domain"], columns="model", values=m)
        close(tab[F], tab["off"])
    st = table("stage_interval")
    table_ap = st.pivot(
        index=["seed", "domain", "model"], columns="metric", values="value"
    ).reset_index()
    table_ap["AP"] = table_ap.early + table_ap.mid + table_ap.late
    q = table_ap.set_index(["seed", "domain", "model"])
    h = public.set_index(["seed", "domain", "model"])
    j = q.index.intersection(h.index)
    close(q.loc[j].AP, h.loc[j].AP)
    actual = e.groupby(["seed", "domain", "model"])[["early", "mid", "late"]].sum()
    j = q.index.intersection(actual.index)
    close(q.loc[j, ["early", "mid", "late"]], actual.loc[j])
    g = add_mean(actual.reset_index(), ["domain", "model"])
    focus = (
        g[g.domain.isin(["SMD", "SKAB"])]
        .groupby(["seed", "model"], as_index=False)[["early", "mid", "late"]]
        .mean()
        .assign(domain="focus")
    )
    z = pd.concat([g, focus], ignore_index=True)
    z["AP"] = z.early + z.mid + z.late
    for n in ["early", "mid", "late", "AP"]:
        w = z.pivot(index=["seed", "domain"], columns="model", values=n)
        z[n + "_vs_F"] = z[n] - z.set_index(["seed", "domain"]).index.map(
            w[F]
        ).to_numpy(dtype=float)
    derive("stage_totals", z)
    prior = table("event_groups", R.parent / "tf_choice_v12")
    assert set(x for x in prior.model.unique() if x in ALL) == set(REF) | {
        "frequency",
        "continuous",
    }
    a = (
        prior[prior.model.isin(REF)]
        .groupby(["seed", "domain", "model"])[["early", "mid", "late", "ap"]]
        .sum()
    )
    x = z.set_index(["seed", "domain", "model"])
    j = x.index.intersection(a.index)
    close(x.loc[j, ["early", "mid", "late", "AP"]], a.loc[j])
    y = table("replacement")
    close(y.normal + y.fault, y.change)
    close(y.A11 - y.A00, y.change)
    close((y.A10 - y.A00 + y.A11 - y.A01) / 2, y.fault)
    v = domain_means(
        y,
        ["A00", "A10", "A01", "A11", "normal", "fault", "change"],
        ["model", "scale", "metric"],
        True,
    )
    w = v.pivot(
        index=["domain", "seed", "model", "metric"],
        columns="scale",
        values=["fault", "normal", "change"],
    )
    close(w.change.raw, w.change.fit)
    for row in v.itertuples():
        close(row.A00, x.loc[(row.seed, row.domain, F), row.metric])
        close(row.A11, x.loc[(row.seed, row.domain, row.model), row.metric])
    w["fault_flip"] = w.fault.raw * w.fault.fit < 0
    w["normal_flip"] = w.normal.raw * w.normal.fit < 0
    w.columns = ["_".join(k).rstrip("_") for k in w.columns]
    derive("sensitivity", w.reset_index())
    derive("decomposition", v)
    pairs = table("real_pairs")
    close(pairs.correct + pairs.wrong + pairs.tie, pairs.n)
    assert (pairs.preserved >= pairs.large_correct).all() and (
        pairs.corrected <= pairs.wrong - pairs.large_wrong
    ).all()
    assert pairs.groupby(["seed", "model"]).n.sum().eq(13483258).all()
    rates = {
        "retained": ("preserved", "correct"),
        "lost": ("reversed", "correct"),
        "fixed": ("corrected", "wrong"),
        "protected": ("large_correct", "correct"),
        "blocked": ("large_wrong", "wrong"),
        "hit_F": ("correct", "n"),
        "ties": ("tie", "n"),
    }
    for key, (a, b) in rates.items():
        pairs[key] = pairs[a] / pairs[b].replace(0, np.nan)
    derive("pair_rates", domain_means(pairs, list(rates), ["model"]))
    dist = table("phase_distribution")
    derive(
        "phase_summary",
        domain_means(
            dist, ["score", "rank", "alarm", "delta", "delta_sd"], ["model", "phase"]
        ),
    )
    w = (
        table("weak_counts")
        .groupby(["seed", "model", "task"], as_index=False)[
            ["false", "positive", "negative", "n"]
        ]
        .sum()
    )
    w["hits"] = w.positive + w.negative
    w["actual_fpr"] = w.false / w.n
    w["actual_tpr"] = w.hits / (2 * w.n)
    c = control[
        (control.path == "raw") & (control.direction == "both") & (control.seed != MEAN)
    ]
    v = w.merge(c, validate="one_to_one", on=["seed", "model", "task"])
    assert len(v) == len(w)
    close(v.actual_fpr, v.source_fpr)
    close(v.actual_tpr, v.source_tpr)
    derive("weak_hits", w)
    rec = table("receiver_interval")
    a = rec[
        (rec.source == "system") & (rec.metric == "auc") & (rec.direction == "both")
    ].set_index(["seed", "task"])
    h = control[
        (control.model == T) & (control.path == "raw") & (control.direction == "both")
    ].set_index(["seed", "task"])
    close(a.value, h.loc[a.index].auc)
    assert len(table("exposure")) == 1920
    assert table("exposure").groupby(["source", "k"]).size().eq(160).all()
    assert table("weights").groupby("seed").initial.nunique().eq(1).all()
    assert table("weights").parameters.eq(897).all()
    assert set(table("support").seed) == {str(k) for k in SEEDS}
    assert len(public) == len(ALL) * 4 * 4
    proof = read(R / "event_sensitivity.json")
    assert proof["seal"] == read(R / "index.json")["seal"] and proof["sha"] == digest(
        R / "event_sensitivity.csv"
    )
    assert not {"start", "end"} & set(e.columns)
    sx = table("event_sensitivity")
    by = e[e.seed != "2025"].pivot_table(
        index=["domain", "task", "event_id"], columns="model", values="ap"
    )
    for row in sx.itertuples():
        dif = by[row.target] - by[row.ref]
        close(dif.loc[(row.domain, row.task, row.event_id)], row.event_delta)
        close(
            dif.loc[row.domain].max()
            if row.rule == "max_gain"
            else dif.loc[row.domain].min(),
            row.event_delta,
        )
    verdict = []
    for k in ["2025", "2026", "2027", MEAN]:
        z = x.xs(k, level=0)
        m = z.AP.unstack()
        a = z.late.unstack()
        cc = control[(control.seed == k) & (control.path == "raw")].set_index(
            ["task", "direction", "model"]
        )

        def score(panel, arm=T, direction="both", field="auc"):
            return cc.loc[(panel, direction, arm), field]

        for domain in ["SMD", "SKAB"]:
            h = m.loc[domain]
            verdict.append(
                (k, domain + "_retention", (h[T] - h[C]) / (h[F] - h[C]), 0.8)
            )
            verdict.append((k, domain + "_C", h[T] - h[C], 0.0))
        for domain in ["PSM", "SWAT"]:
            verdict.append(
                (
                    k,
                    domain + "_protection",
                    m.loc[domain, T] - m.loc[domain, "Z0"],
                    -0.01,
                )
            )
        verdict.extend(
            [
                (k, "M_Z0", m.loc["focus", T] - m.loc["focus", "Z0"], 0.02),
                (k, "M_C", m.loc["focus", T] - m.loc["focus", C], 0.0),
                (
                    k,
                    "late",
                    a.loc["focus", T],
                    (a.loc["focus", F] + a.loc["focus", V]) / 2,
                ),
                (k, "old", score("timing_old"), 0.92),
                (k, "hEL", score("timing_old", T, "hEL"), 0.88),
                (k, "hLE", score("timing_old", T, "hLE"), 0.88),
                (k, "new_lag", score("timing_v13") - score("timing_v13", "Z0"), -0.01),
            ]
        )
        for field in ["auc", "tpr_at"]:
            verdict.append(
                (
                    k,
                    "weak_" + field,
                    score("v138", field=field) - score("v138", C, field=field),
                    0.0,
                )
            )
    decision = pd.DataFrame(verdict, columns=["seed", "test", "value", "criterion"])
    decision["met"] = np.where(
        decision.criterion == 0,
        decision.value > 0,
        decision.value >= decision.criterion,
    )
    derive("criteria", decision)


if __name__ == "__main__":
    main()
