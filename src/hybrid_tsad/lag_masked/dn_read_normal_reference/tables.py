"""Build all paired summaries from exportable aggregates on CPU."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from ..balanced_interaction.tables import (
    M,
    READ,
    PANEL,
    FILE,
    paired,
    check,
    summarize,
    events,
    rank_counts,
    event_summary,
    aggregate_risks,
    file_spread,
)
from ..visibility_generic.tables import read, write

PAIRS = tuple(("NREF", a) for a in ("S", "Z", "U"))


def tables(root):
    def f(k):
        return read(root, k)

    def emit(k, df):
        return write(root, k, df)

    prior = root.parent / "dn_read_adapt"

    def prev(name):
        return read(prior, name)

    tr = f("training")
    assert (
        len(tr) == tr.checkpoint.nunique() == 6
        and tr.active.eq(8345).all()
        and tr.steps.eq(2000).all()
    )
    assert (
        tr.permission.eq("diagnostic_normal_reference").all()
        and tr.condition.eq("NREF").all()
    )
    assert tr.code.nunique() == 1
    plans = f("plans").set_index("domain")
    cov = f("coverage")
    dist = f("distribution")
    assert (
        len(cov) == 29
        and cov.clean.all()
        and (cov.slots == cov.replaced + cov.unchanged).all()
    )
    plan = json.loads(
        (Path(__file__).parent.parent / "dn_read_adapt" / "plan.json").read_text()
    )
    orig = prev("training").set_index(["seed", "condition"])
    assert not tr.duplicated(["seed", "domain"]).any()
    for r in tr.itertuples():
        z = plan["z"][str(r.seed)]
        assert z["checkpoint"] == r.parent and float(z["weight"]) == r.weight
        old = orig.loc[(r.seed, r.domain)]
        for k in ("parent", "source_masks", "weight", "plan", "stream", "target_masks"):
            assert getattr(r, k) == old[k]
            if k != "target_masks":
                assert getattr(r, k) == orig.loc[(r.seed, "S"), k]
        row = plans.loc[r.domain]
        assert r.schedule == row["file"] and r.target_plan == row.target_plan
        assert r.original_plan == old.target_plan == row.original
        c = cov[cov.domain == r.domain]
        assert c.slots.sum() == 32000 and c.replaced.sum() == row.replaced
        assert c.candidates.sum() == row["unique"]
        d = dist[(dist.domain == r.domain) & (dist.arm == "NREF")].merge(c, on="task")
        assert (
            len(d) == len(c)
            and d["unique"].eq(d.candidates).all()
            and d.slots.eq(d["unique"] + d.repeats).all()
        )
    grad = f("curve")
    assert len(grad) == 126 and grad.groupby(["seed", "role"]).size().eq(21).all()
    freeze = f("preservation")
    assert len(freeze) == 72 and freeze.groupby("seed").frozen.nunique().eq(1).all()
    assert set(zip(freeze.seed, freeze.frozen)) == set(
        zip(prev("preservation").seed, prev("preservation").frozen)
    )
    assert freeze.groupby(["seed", "role", "step"]).panel.nunique().eq(3).all()
    assert set(freeze.step) == {0, 1, 1000, 2000}
    assert (
        freeze[["h0", "h1", "h2", "h3", "h4", "mean_patch", "own", "own_score"]]
        .max()
        .max()
        <= 2e-5
    )
    assert (freeze.step.eq(0) == freeze.delta.eq(0)).all()
    reload = f("reload")
    assert len(reload) == 6 and reload.max_abs.max() < 2e-5
    # score.Graph.check already enforces atol + rtol * abs(reference) per element.
    # The maximum raw difference over seven fields is not a normalized error.
    sc = f("scores")
    assert len(sc) == 348 and sc.model.nunique() == 18 and np.isfinite(sc.error).all()
    for r in reload.itertuples():
        assert set(sc.loc[(sc.seed == r.seed) & (sc.role == r.role), "model"]) == {
            r.checkpoint
        }
    m = f("metrics")
    assert len(m) == 348 and not m.duplicated(["task", "arm", "seed"]).any()
    assert (
        m.panel.eq("query").all()
        and m.groupby("task")[["lo", "hi", "positives"]].nunique().eq(1).all().all()
    )
    cols = M + READ
    assert np.isfinite(m[cols]).all().all()
    idx = ["task", "seed", "arm"]
    before = prev("metrics").set_index(idx).sort_index()
    after = m[m.arm != "NREF"].set_index(idx).sort_index()
    assert len(before) == 261
    m["access"] = m.arm.map(
        {
            "Z": "source",
            "S": "source_continuation",
            "U": "mixed_unlabeled",
            "NREF": "diagnostic_normal_reference",
        }
    )
    emit("by_record", m)
    assert before.index.equals(after.index)
    check(before[cols], after[cols])
    check(m.own_AP + m.read_AP, m.joint_AP)
    check(m.joint_AP + m.order_gap + m.cosine_gap, m.AP)
    cuts = pd.concat([prev("normal"), f("normal")])
    assert cuts.n.eq(510).all() and len(cuts) == 18
    b = m.assign(
        role=np.where(
            m.arm == "NREF", "NREF-" + m.domain, np.where(m.arm == "U", m.domain, m.arm)
        )
    ).merge(cuts, on=["seed", "role"])
    assert len(b) == len(m)
    check(b.cut, b.threshold)
    seeds = emit(
        "by_seed", m.groupby(PANEL + ["seed", "arm"], as_index=False)[cols].mean()
    )
    emit(
        "main",
        summarize(seeds, PANEL + ["arm"], cols).merge(
            m[["arm", "access"]].drop_duplicates(), on="arm"
        ),
    )
    diff = paired(m, FILE + ["seed"], cols, PAIRS)
    effects = emit(
        "effects",
        diff.groupby(PANEL + ["seed", "comparison"], as_index=False)[cols].mean(),
    )
    pair = summarize(effects, PANEL + ["comparison"], cols, True)
    interval = (
        f("ap_intervals")
        .query("seed=='mean'")
        .rename(columns={"statistic": "comparison", "AP": "estimate"})
    )
    pair = pair.merge(interval, on=["domain", "comparison"], validate="one_to_one")
    assert len(pair) == 6
    check(pair.AP, pair.estimate)
    emit("paired", pair)
    files = emit("device_seed", diff[diff.domain == "SMD"])
    devices = emit(
        "devices", summarize(files, FILE + ["comparison"], M + ["read_AP"], True)
    )
    emit("device_summary", file_spread(devices, M))
    emit("device_spread_seed", file_spread(files, M, True))
    per = emit(
        "events", rank_counts(events(f("events_seed"), f("rank_parts"), PAIRS), m)
    )
    es, cases = event_summary(per)
    emit("event_summary", es)
    emit("cases", cases)
    b = pair.merge(
        es.query("duration=='all'"), on=PANEL + ["comparison"], validate="one_to_one"
    )
    check(b.AP, b.macro_AP_change)
    check(b.read_AP, b.macro_read_change)
    for name, x in aggregate_risks(f("levels"), PAIRS).items():
        emit(name, x)
    raw = pd.concat([prev("control_cells"), f("control_cells")], ignore_index=True)
    assert len(f("controlled_banks")) == 36
    assert len(raw) == 18 * 6 * 2 * (3 * 5 + 3)
    dims = ["level", "task", "direction"]
    measures = ["auc", "ap", "normal", "edited", "gap"]
    for key, tags in [
        ("mechanism", dims),
        ("noise", dims + ["noise"]),
        ("strata", dims + ["noise", "lag"]),
    ]:
        sub = raw.groupby(tags + ["seed", "role"], as_index=False)[measures].mean()
        emit(key + "_seed", sub)
        emit(key, summarize(sub, tags + ["role"], measures))
        deltas = paired(
            sub.rename(columns={"role": "arm"}),
            tags + ["seed"],
            measures,
            [("NREF-" + a, b) for a in ("PSM", "SMD") for b in ("S", "Z", a)],
        )
        emit(key + "_effects", deltas)
        emit(
            key + "_paired",
            summarize(deltas, tags + ["comparison"], ["auc", "gap"], True),
        )
    print(
        "6 labeled references, source and mask identities, 348 QUERY rows, 261 archived scores and event sums verified."
    )


if __name__ == "__main__":
    tables(Path(sys.argv[1]))
