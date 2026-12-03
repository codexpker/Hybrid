"""Rebuild the three paper tables and matched contrasts from sealed full-precision rows."""

from pathlib import Path
import numpy as np
import pandas as pd
from build_normal_evidence import M, formatted, summarize

DOC = Path(__file__).resolve().parents[1] / "docs/experiments"
OUT = DOC / "protected_peer_state"
PREV = DOC / "protected_target_response"
KEY = ["task", "seed", "panel", "start", "stop", "positives"]
RIGHTS = {
    "Z": "TEP + HAI normal source",
    "U": "Mixed FIT + source, robust",
    "replay": "Mixed FIT + source, ordinary",
    "N": "Known-normal target FIT + source",
    "F": "Normal support + one event + source",
    "normal_support": "Normal support + source",
    "random_F": "Normal support + one event + source replay, random network",
}
LABEL = {
    "protected_peer": "receiver peer",
    "protected_summary": "four-coordinate summary",
    "protected_uniform": "uniform peers",
}


def domain(t):
    return t.task.where(~t.task.str.startswith("machine"), "SMD")


def dump(t, base, pretty=None):
    t.to_csv(OUT / (base + ".csv"), index=False)
    x = (t if pretty is None else pretty).copy()
    if "domain" in x:
        x["domain"] = x.domain.replace({"SWAT": "SWaT"})
    (OUT / (base + ".md")).write_text(
        x.to_markdown(index=False, floatfmt=".5f") + "\n", encoding="utf-8"
    )
    (OUT / (base + ".tex")).write_text(
        x.to_latex(index=False, escape=True, float_format="%.5f"), encoding="utf-8"
    )


def main():
    e = pd.read_csv(OUT / "entity.csv")
    assert e.check.max() < 1e-10
    e["arm"] = e.variant.map(LABEL)
    assert e.arm.notna().all()
    e["domain"] = domain(e)
    elig = set(e.query("name=='F'").task)
    original = set(pd.read_csv(PREV / "entity.csv").query("name=='F'").task)
    assert len(elig) == 12 and elig == original
    smd = sorted(t for t in e.task.unique() if t.startswith("machine"))
    assert len(smd) == 28 and sum(t in elig for t in smd) == 10
    pd.DataFrame(
        {
            "task": smd,
            "F_status": [
                "eligible" if t in elig else "NA: insufficient support" for t in smd
            ],
        }
    ).to_csv(OUT / "support_eligibility.csv", index=False)
    old = pd.read_csv(PREV / "entity.csv")
    z = (
        pd.read_csv(DOC / "normal_evidence/published_entity.csv")
        .query("variant=='normal_evidence' and name=='Z'")
        .copy()
    )
    old = pd.concat([old, z], ignore_index=True).assign(arm="ten parameter parent")
    old["domain"] = domain(old)
    # A hash identifies each archived parent; the new neural source weight is a separate asset.
    identity_keys = [
        "task",
        "seed",
        "panel",
        "start",
        "stop",
        "positives",
        "name",
        "parent",
    ]
    old_keys = set(old[identity_keys].itertuples(index=False, name=None))
    assert set(e[identity_keys].itertuples(index=False, name=None)) <= old_keys
    source = pd.read_csv(OUT / "source_learning.csv")
    assert source.groupby("seed").plan.nunique().eq(1).all()
    assert source.params.eq(757).all()
    for _, curve in source.groupby(["seed", "arm"]):
        expected = curve.groupby("step").select.mean().idxmin()
        assert curve.selected.eq(expected).all()
    ids = pd.read_csv(OUT / "identities.csv")
    assert (
        len(ids) == 342
        and not ids.duplicated(["task", "seed", "init", "variant"]).any()
    )
    costs = (
        ids.groupby(["task", "seed", "init"])
        .agg(
            seconds=("group_seconds", "max"),
            prepare_seconds=("group_prepare_seconds", "max"),
        )
        .reset_index()
    )
    costs.to_csv(OUT / "group_cost.csv", index=False)
    src_seconds = source.drop_duplicates(["seed", "arm"]).seconds.sum()
    costs_summary = pd.DataFrame(
        [
            {
                "stage": "Source representation fits including SELECT and feature preparation",
                "process_seconds": src_seconds,
            },
            {
                "stage": "Target preparation, training and normal diagnostics",
                "process_seconds": costs.prepare_seconds.sum(),
            },
            {
                "stage": "Shared panel scoring and bank writes",
                "process_seconds": (costs.seconds - costs.prepare_seconds).sum(),
            },
        ]
    )
    costs_summary.to_csv(OUT / "cost.csv", index=False)
    data = pd.concat([e, old], ignore_index=True)
    assert not data.duplicated(KEY + ["name", "arm"]).any()
    pub = e.query("panel=='public'").copy()
    pub["name"] = pub.arm
    tab = summarize(pub).assign(
        rights=RIGHTS["Z"] + " / existing target scaler",
        availability="At eight-point block end",
    )
    prev = pd.read_csv(PREV / "public.csv")
    pub = pd.concat([tab, prev], ignore_index=True)[prev.columns]
    dump(pub, "table1_public", formatted(pub))
    q = data.query("panel=='query'")
    results = []
    contrasts = []
    entities = []
    for cohort, s in (
        ("all", q[q.name.isin(["Z", "replay", "U", "N"])]),
        ("support eligible", q[q.task.isin(elig)]),
    ):
        t = s.copy()
        t["name"] = t.arm + " / " + t.name
        rows = summarize(t).assign(cohort=cohort)
        rows["rights"] = rows.model.str.split(" / ").str[-1].map(RIGHTS)
        assert (
            rows.query("domain=='SMD'").entities.eq(28 if cohort == "all" else 10).all()
        )
        results.append(rows)
        terms = [
            (a, m, a, "Z")
            for a in ("receiver peer", "four-coordinate summary")
            for m in ("U", "replay", "N")
        ]
        terms += [("receiver peer", "U", "receiver peer", "replay")]
        if cohort == "support eligible":
            terms += [
                ("receiver peer", a, "receiver peer", b)
                for a, b in (
                    ("F", "Z"),
                    ("normal_support", "Z"),
                    ("F", "normal_support"),
                    ("F", "random_F"),
                )
            ]
        terms += [
            ("receiver peer", m, a, m)
            for m in s.name.unique()
            for a in ("four-coordinate summary", "ten parameter parent")
        ]
        terms += [("receiver peer", "Z", "uniform peers", "Z")]
        for a, m, b, n in terms:
            ls = s[(s.arm == a) & (s.name == m)].set_index(KEY)[M]
            rs = s[(s.arm == b) & (s.name == n)].set_index(KEY)[M]
            assert len(ls) > 0 and set(ls.index) == set(rs.index), (a, m, b, n)
            d = (ls - rs).reset_index()
            d["domain"] = domain(d)
            d["name"] = f"{a} {m} minus {b} {n}"
            d["cohort"] = cohort
            contrasts.append(summarize(d).assign(cohort=cohort))
            entities.append(d)
    t = pd.concat(results, ignore_index=True)
    dump(t, "table2_target", formatted(t))
    t = pd.concat(contrasts, ignore_index=True)
    dump(t, "paired", formatted(t))
    d = pd.concat(entities, ignore_index=True)
    d.to_csv(OUT / "paired_entity.csv.gz", index=False)
    dev = d.query("domain=='SMD'").groupby(["cohort", "name", "task"]).AP.mean()
    spread = []
    for (c, m), v in dev.groupby(level=[0, 1]):
        gain = v.clip(lower=0)
        spread.append(
            dict(
                cohort=c,
                comparison=m,
                devices=len(v),
                mean=v.mean(),
                median=v.median(),
                wins=int((v > 0).sum()),
                ties=int((v == 0).sum()),
                losses=int((v < 0).sum()),
                largest_gain_share=gain.max() / gain.sum() if gain.sum() else np.nan,
            )
        )
    pd.DataFrame(spread).to_csv(OUT / "device_spread.csv", index=False)
    normal = pd.read_csv(OUT / "normal_windows.csv")
    normal["arm"] = normal.variant.map(LABEL)
    old_normal = pd.read_csv(PREV / "normal_entity.csv").assign(
        arm="ten parameter parent"
    )
    normal = pd.concat([normal, old_normal], ignore_index=True)
    normal["domain"] = domain(normal)
    axes = ["domain", "arm", "mode"]
    val = ["level_MAE", "level_MSE", "response_MSE", "NLL"]
    res = normal.groupby(axes + ["seed"])[val].mean().groupby(level=axes)
    dump(
        res.mean().join(res.std().add_suffix("_seed_sd")).reset_index(), "table3_normal"
    )
    bank = pd.concat(
        [pd.read_csv(p) for p in sorted(OUT.glob("mechanism_20*.csv.gz"))],
        ignore_index=True,
    )
    assert len(bank) > 0 and bank.seed.nunique() == 3 and bank.init.nunique() == 2
    previous_probe = pd.read_csv(PREV / "mechanism_entity.csv.gz")
    previous_probe = previous_probe[
        ~((previous_probe["init"] == "random") & (previous_probe["mode"] == "Z"))
    ].copy()
    previous_probe = previous_probe.rename(columns={"auc": "system_auc"}).assign(
        arm="ten parameter parent", local_auc=np.nan
    )
    bank = pd.concat([bank, previous_probe], ignore_index=True)
    bank["domain"] = domain(bank)
    bank.loc[bank.init == "random", "mode"] = "random_F"
    # Average lag/noise settings within endpoint, devices within seed, then seeds.
    keys = ["domain", "arm", "mode", "bank", "end", "contrast"]
    res = (
        bank.groupby(keys + ["task", "seed"])[["local_auc", "system_auc"]]
        .mean()
        .groupby(level=keys + ["seed"])
        .mean()
        .groupby(level=keys)
    )
    mech = res.mean().join(res.std().add_suffix("_seed_sd")).reset_index()
    mech.to_csv(OUT / "mechanism_summary.csv", index=False)
    t = mech.query("domain=='source'")
    dump(t, "table3_mechanism")
    ab = data.query("panel=='public'").copy()
    ab["name"] = ab.arm
    t = summarize(ab)
    dump(t, "table3_structure", formatted(t))
    att = pd.read_csv(OUT / "attribution.csv")
    att["domain"] = domain(att)
    cols = ["median_delta", "rank_delta", "rank_down", "score_p95", "score_p99"]
    summary = (
        att.groupby(["domain", "variant", "name", "group", "coverage"])
        .agg(
            **{k: (k, "mean") for k in cols},
            rows=("n", "size"),
            represented_windows=("n", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "ranking_summary.csv", index=False)


if __name__ == "__main__":
    main()
