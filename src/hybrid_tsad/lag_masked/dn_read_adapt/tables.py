"""Build all paired summaries from exportable aggregates on CPU."""

from pathlib import Path
import sys
import json
import numpy as np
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

PAIRS = (("U", "S"), ("U", "Z"), ("S", "Z"))


def tables(root):
    def f(k):
        return read(root, k)

    def emit(k, df):
        return write(root, k, df)

    prior = root.parent / "preserved_own_read"
    tr = f("training")
    plan = json.loads(Path(__file__).with_name("plan.json").read_text())
    assert (
        len(tr) == 9
        and tr.checkpoint.nunique() == 9
        and tr.active.eq(8345).all()
        and tr.steps.eq(2000).all()
    )
    assert tr.code.nunique() == 1
    for seed, x in tr.groupby("seed"):
        z = plan["z"][str(seed)]
        assert (
            set(x.condition) == {"S", "PSM", "SMD"}
            and (x.parent == z["checkpoint"]).all()
        )
        assert (
            x.weight.eq(float(z["weight"])).all()
            and x.plan.eq(z["plan"]).all()
            and x.stream.eq(z["stream"]).all()
        )
        assert x.source_masks.nunique() == 1
        for a in ["PSM", "SMD"]:
            assert x.loc[x.condition == a, "target_plan"].item() == plan["targets"][a]
    grad = f("curve")
    assert len(grad) == 189 and grad.groupby(["seed", "role"]).size().eq(21).all()
    assert (grad.target_grad.eq(0) == grad.role.eq("S")).all()
    freeze = f("preservation")
    assert len(freeze) == 108 and freeze.groupby("seed").frozen.nunique().eq(1).all()
    assert freeze.groupby(["seed", "role", "step"]).panel.nunique().eq(3).all()
    assert set(freeze.step) == {0, 1, 1000, 2000}
    assert (
        freeze[["h0", "h1", "h2", "h3", "h4", "mean_patch", "own", "own_score"]]
        .max()
        .max()
        <= 2e-5
    )
    assert (freeze.step.eq(0) == freeze.delta.eq(0)).all()
    z = f("zero")
    assert (
        z.source.nunique() == z.edits.nunique() == 1 and z.delta_relative.max() < 1e-4
    )
    reload = f("reload")
    assert len(reload) == 12 and reload.max_abs.max() < 2e-5
    # score.Graph.check already enforces atol + rtol * abs(reference) per element.
    # The maximum raw difference over seven fields is not a normalized error.
    sc = f("scores")
    assert len(sc) == 261 and sc.model.nunique() == 12 and np.isfinite(sc.error).all()
    for r in reload.itertuples():
        assert set(sc.loc[(sc.seed == r.seed) & (sc.role == r.role), "model"]) == {
            r.checkpoint
        }
    m = f("metrics")
    assert len(m) == 261 and not m.duplicated(["task", "arm", "seed"]).any()
    assert (
        m.panel.eq("query").all()
        and m.groupby("task")[["lo", "hi", "positives"]].nunique().eq(1).all().all()
    )
    cols = M + READ
    assert np.isfinite(m[cols]).all().all()
    idx = ["task", "seed"]
    before = (
        read(prior, "metrics")
        .query("arm=='DN-Read' and panel=='query'")
        .set_index(idx)
        .sort_index()
    )
    after = m[m.arm == "Z"].set_index(idx).sort_index()
    assert before.index.equals(after.index)
    check(before[M], after[M])
    check(m.own_AP + m.read_AP, m.joint_AP)
    check(m.joint_AP + m.order_gap + m.cosine_gap, m.AP)
    cuts = f("normal")
    assert cuts.n.eq(510).all() and len(cuts) == 12
    b = m.assign(role=np.where(m.arm == "U", m.domain, m.arm)).merge(
        cuts, on=["seed", "role"]
    )
    assert len(b) == len(m)
    check(b.cut, b.threshold)
    seeds = emit(
        "by_seed", m.groupby(PANEL + ["seed", "arm"], as_index=False)[cols].mean()
    )
    emit("main", summarize(seeds, PANEL + ["arm"], cols))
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
    raw = f("control_cells")
    assert len(f("controlled_banks")) == 72
    assert len(raw) == 12 * 6 * 2 * (3 * 5 + 3)
    dims = ["level", "task", "direction"]
    measures = ["auc", "ap", "normal", "edited", "gap"]
    for key, tags in [
        ("mechanism", dims),
        ("noise", dims + ["noise"]),
        ("strata", dims + ["noise", "lag"]),
    ]:
        sub = raw.groupby(tags + ["seed", "role"], as_index=False)[measures].mean()
        emit(key + "_seed", sub)
        if key == "mechanism":
            old = read(prior, "mechanism_seed").query(
                "comparison=='DN-Read' and task in ['weak','timing']"
            )
            ids = tags + ["seed"]
            c = old.merge(sub[sub.role == "Z"], on=ids, validate="one_to_one")
            assert len(c) == len(old) == 48
            check(c.auc_x, c.auc_y)
        emit(key, summarize(sub, tags + ["role"], measures))
        deltas = paired(
            sub.rename(columns={"role": "arm"}),
            tags + ["seed"],
            measures,
            [(a, b) for a in ("PSM", "SMD") for b in "SZ"] + [("S", "Z")],
        )
        emit(key + "_effects", deltas)
        emit(
            key + "_paired",
            summarize(deltas, tags + ["comparison"], ["auc", "gap"], True),
        )
    print(
        "9 continuations, 12 reloads, 261 QUERY records, 87 Z replays, 48 Z control means and all event sums verified."
    )


if __name__ == "__main__":
    tables(Path(sys.argv[1]))
