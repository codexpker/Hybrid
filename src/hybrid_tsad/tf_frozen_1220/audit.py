"""Read-only public checks. --derive also writes the two presentation tables."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
DOC = SRC.parents[2] / "docs/experiments/tf_frozen_1220"
MAIN = "2026-27"


def table(name):
    return pd.read_csv(DOC / (name + ".csv"), float_precision="round_trip")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify():
    def read(n):
        return json.loads((DOC / (n + ".json")).read_bytes())

    seal, lock, run = map(read, ["sealed", "lock", "verification"])
    assert run["seal"] == sha((DOC / "sealed.json").read_bytes())
    assert seal["files"]["lock.json"] == sha((DOC / "lock.json").read_bytes())
    assert lock["stamp"] < seal["time"] < run["start"] and lock["steps"] == 0
    for name, digest in {**seal["code"], "protocol.md": lock["protocol"]}.items():
        assert sha((SRC / name).read_bytes()) == digest, name
    text = (SRC / "freeze.py").read_bytes()
    before = text.replace(b"import records, numeric", b"import INPUT, records, numeric")
    for row in run["runs"]:
        assert row["code"] == sha(
            before if row["job"] in ("register", "prepare") else text
        )
        assert row["start"] + row["seconds"] < seal["time"]
    a = table("A_strata")
    q = table("A_numpy")
    for model in ("W", "W1"):
        m = a[(a.model == model) & (a.direction == "both")].sort_values("stratum")
        u = q[q.model == model].sort_values("stratum")
        assert len(m) == 6 and m.n.sum() == 12288 and u.inputs_equal.all()
        assert u.max_abs.max() < 3e-6
        np.testing.assert_allclose(m.auc, u.auc + u.auc_error, atol=1e-14)
        np.testing.assert_array_equal(m.tpr, u.tpr)
    h = table("A_shortfall")
    np.testing.assert_allclose(h.masked, h.lower)
    np.testing.assert_allclose(h.joint, h.intersection / h.n)
    cov = table("B_coverage")
    assert (
        len(cov) == len(lock["plan"]) == 67
        and cov.usable.sum() == 6626
        and cov.clean.sum() == 5575
    )
    for t, (lo, hi), origin, _, _ in lock["plan"]:
        first = lo if t.startswith("sk_") else origin + 191
        assert cov.set_index("record").loc[t, "total"] == len(range(first, hi, 192))
        if t in ["PSM", "SWAT"]:
            assert first == lo - 420
    b = table("B_records")
    assert b.loc[b.n < 20, ["tpr", "fpr"]].isna().all().all() and b.fpr.max() <= 0.05
    keys = ["domain", "level", "subset", "seed", "direction", "model"]
    agg = (
        b.groupby(keys + ["file"])[["auc", "tpr", "win", "fpr"]]
        .mean()
        .groupby(keys)
        .mean()
    )
    np.testing.assert_allclose(
        agg, table("B_injected").set_index(keys).sort_index()[agg.columns], atol=1e-14
    )
    both = (
        agg.reset_index()
        .query("direction=='both' & seed in ['shared','2026-27']")
        .set_index(["domain", "subset", "level", "model"])
    )
    # Bootstrap multiplicity cannot increase the original panel resolution.
    effect = table("B_effect")
    bad = effect.estimate.isna() & effect.valid.gt(0)
    if "--derive" in sys.argv and bad.any():
        assert set(effect.loc[bad, "metric"]) <= {"tpr", "fpr"}
        effect.loc[bad, ["low", "high"]] = np.nan
        effect.loc[bad, "valid"] = 0
        effect.to_csv(DOC / "B_effect.csv", index=False, float_format="%.17g")
    undefined = effect[effect.estimate.isna()]
    assert undefined[["low", "high"]].isna().all().all() and undefined.valid.eq(0).all()
    for r in effect.itertuples():
        key = (r.domain, r.subset, r.level)
        vals = both[r.metric]
        np.testing.assert_allclose(
            vals[key + ("W",)] - vals[key + (r.contrast[2:],)], r.estimate, atol=1e-14
        )
    c = table("C_records")
    assert len(c) == 29 * 2 * 4 * 3
    assert (
        c.groupby(["record", "model", "seed"])[["AP", "ROC_AUC"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    sched = table("C_schedule").set_index("record")
    assert (
        sched.n.min() >= 511
        and sched.gap.min() >= 0
        and sched["query"].sum() == 64629 + 439946
    )
    prior = pd.read_csv(DOC.parent / "tf_local_v13/overall.csv")
    totals = []
    for axis, frame, agg in [
        ("public", table("B_public_records"), table("B_public")),
        ("query", c.query("rule=='source'"), table("C_query").query("rule=='source'")),
    ]:
        idcols = ["domain", "model", "seed"]
        keys = ["AP", "ROC_AUC", "tpr_at", "fpr", "tpr"]
        x = frame.groupby(idcols + ["file"])[keys].mean().groupby(idcols).mean()
        np.testing.assert_allclose(
            x, agg.set_index(idcols).sort_index()[keys], atol=1e-14
        )
        old = (
            prior[prior.panel == axis]
            .rename(columns=dict(source_fpr="fpr", source_tpr="tpr"))
            .set_index(idcols)
        )
        x = x.loc[x.index.get_level_values("seed") != "shared"]
        np.testing.assert_allclose(x, old.loc[x.index, keys], atol=1e-14, rtol=0)
        for domain, g in frame.query("seed=='2026-27' & model=='Z0'").groupby("domain"):
            t = sched.loc[g.record] if axis == "query" else None
            if t is not None:
                np.testing.assert_array_equal(t["query"], g.points)
            totals.append(
                dict(
                    axis=axis,
                    domain=domain,
                    records=len(g),
                    files=g.file.nunique(),
                    points=int(g.points.sum()),
                    positives=int(g.positives.sum()),
                    events=int(g.events.sum()),
                    tail=int(t["tail"].sum()) if t is not None else 0,
                )
            )
    totals = pd.DataFrame(totals)
    real = (
        table("B_public")
        .query("seed in ['shared','2026-27']")
        .pivot(index="domain", columns="model", values="AP")
    )
    weak = table("B_injected").query(
        "direction=='both' & level=='all' & subset=='normal' & seed in ['shared','2026-27']"
    )
    ideal = (
        table("A_mean")
        .query("direction=='both' & seed in ['shared','2026-27']")
        .set_index("model")
    )
    rows = []
    for domain, r in real.iterrows():
        v = weak[weak.domain == domain].set_index("model")
        for m in lock["models"][2:]:
            rows.append(
                dict(
                    domain=domain,
                    model=m,
                    public_AP_minus_W=r[m] - r.W,
                    normal_injection_auc_minus_W=v.auc[m] - v.auc.W,
                    normal_injection_tpr_minus_W=v.tpr[m] - v.tpr.W,
                    ideal_tpr_minus_W=ideal.tpr[m] - ideal.tpr.W,
                )
            )
    for name, df in [("counts", totals), ("tradeoff", pd.DataFrame(rows))]:
        if "--derive" in sys.argv:
            df.to_csv(DOC / (name + ".csv"), index=False, float_format="%.17g")
        pd.testing.assert_frame_equal(df, table(name), check_dtype=False)
    print(totals.to_string(index=False))
    print("PASS - public checks only")


if __name__ == "__main__":
    verify()
