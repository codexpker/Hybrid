"""Offline reconstruction, with no weights, raw signals or target labels."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from ..visibility_generic.tables import controlled, read, write, checked
from ..balanced_interaction.tables import (
    M,
    READ,
    PANEL,
    FILE,
    RECORD,
    paired,
    check,
    summarize,
    events,
    rank_counts,
    event_summary,
    aggregate_risks,
    file_spread,
)
from .design import ARMS, SEEDS, PAIRS, PARENTS, READ as GROUPS, active


def contrasts(x):
    return {a + "-" + b: x[a] - x[b] for a, b in PAIRS}


def lineage(root):
    def f(x):
        return read(root, x)

    weights = f("lambdas")
    training = f("training")
    params = f("parameters")
    assert (
        len(weights) == 3
        and len(training) == 6
        and training.checkpoint.nunique() == 6
        and training.steps.eq(2000).all()
    )
    assert training.code.nunique() == 1 and set(training.code) == set(weights.code)
    assert not params.name.duplicated().any()
    for arm, name in zip(ARMS[2:], ["all", "read"], strict=True):
        sub = training.query("arm==@arm")
        assert set(sub.seed) == set(SEEDS)
        assert params.name.map(lambda k: active(k, arm)).eq(params[name]).all()
        assert sub.active.eq(params.loc[params[name], "n"].sum()).all()
    assert params.loc[params["read"], "n"].sum() == 8345
    assert f("reload").cpu_error.max() < 2e-5
    checks = f("checks")
    assert (
        checks[["N_relative", "DN_relative"]].max().max() < 1e-4
        and checks.drop(
            columns=["seed", "N_norm", "DN_norm", "N_relative", "DN_relative"]
        )
        .max()
        .max()
        < 2e-5
    )
    guard = f("preservation")
    assert len(guard) == 54 and guard.before.eq(guard.after).all()
    fixed = guard.query("arm=='DN-Read'")
    assert fixed.groupby(["seed", "step"]).panel.nunique().eq(3).all()
    assert (
        fixed[["h0", "h1", "h2", "h3", "h4", "mean_patch", "own", "own_score"]]
        .max()
        .max()
        <= 2e-5
    )
    assert (
        fixed.joint_score.min() > 0
        and (fixed[["delta_" + k for k in GROUPS]] > 0).all().all()
    )
    iso = f("isolation")
    assert len(iso) == 24 and iso.hidden.max() < 1e-6
    probes = f("probes")
    assert probes.groupby("seed").size().eq(8).all()
    for row in weights.itertuples():
        sub = training[training.seed == row.seed]
        assert (
            sub.parent.eq(PARENTS[row.seed]).all() and sub.config.eq(row.sha256).all()
        )
        assert (
            sub.weight.eq(row.weight).all()
            and sub.stream.nunique() == sub.plan.nunique() == 1
        )
        check(row.weight, probes.loc[probes.seed.eq(row.seed), "ratio"].median())
    c = f("curves")
    assert c.groupby(["arm", "seed"]).size().eq(21).all()
    assert c[["normal_grad", "aux_grad", "read_grad"]].min().min() > 0
    first = c[c.step.eq(1)].set_index(["arm", "seed"]).sort_index()
    fields = ["source0", "source1", "TEP_all", "HAI_all", "read_grad"]
    np.testing.assert_allclose(
        first.loc["DN-Read", fields], first.loc["DN-All", fields], rtol=2e-5, atol=2e-5
    )
    assert c.groupby(["seed", "step"]).arm.nunique().eq(2).all()
    write(
        root,
        "dn_trace",
        c[c.step.gt(1000)]
        .groupby(["seed", "arm"], as_index=False)[
            ["TEP_edited", "HAI_edited", "TEP_peer", "HAI_peer"]
        ]
        .mean(),
    )
    x = pd.read_csv(root / "quartets.csv.gz")
    assert (
        len(x) == 41472
        and not x.duplicated(
            ["arm", "seed", "bank", "lag", "noise", "level", "id"]
        ).any()
    )
    banks = f("controlled_banks")
    assert (
        len(banks) == 72
        and banks.groupby(["seed", "k"])[["bank", "positive"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert len(f("background_identity")) == 6
    for r in f("reload").itertuples():
        assert set(banks[(banks.seed == r.seed) & (banks.arm == r.arm)].model) == {
            r.checkpoint
        }
    print(
        "6 continuations, 54 own checks, 12 CPU reloads and 41472 background-level observations verified"
    )


def public(root, *, arms=ARMS, pairs=PAIRS, archived=("G-M0",)):
    n = len(arms) * len(SEEDS)
    comparisons = 6 * len(pairs)

    def f(x):
        return read(root, x)

    scores = f("scores")
    assert scores.model.nunique() == n - 3 and len(scores) == 72 * n + 29 * 3
    assert scores.source.eq("archived").equals(scores.arm.isin(archived))
    for r in f("reload").itertuples():
        assert set(scores[(scores.seed == r.seed) & (scores.arm == r.arm)].model) == {
            r.checkpoint
        }
    cuts = f("normal").set_index(["arm", "seed"])
    assert len(cuts) == n and cuts.n.eq(510).all()
    m = f("metrics")
    check(m.cut, cuts.loc[pd.MultiIndex.from_frame(m[["arm", "seed"]]), "threshold"])
    assert len(m) == 93 * n and not m.duplicated(RECORD + ["arm", "seed"]).any()
    assert m.groupby(RECORD)[["lo", "hi", "n", "positives"]].nunique().eq(1).all().all()
    ref = f("references").query("arm=='Generic'").assign(arm="G-M0")
    checked(
        ref,
        m.query("arm=='G-M0'"),
        RECORD + ["seed", "arm", "lo", "hi", "n", "positives"],
        M,
    )
    # The original public bank contains only official, own MAE and joint MAE.
    cols = M + [k for k in READ if k not in ("direct_AP", "order_gap", "cosine_gap")]
    assert np.isfinite(m[cols]).all().all()
    check(m.own_AP + m.read_AP, m.joint_AP)
    extra = m.dropna(subset=["direct_AP"])
    assert len(extra) == 93 * (n - 3) + 29 * 3
    check(extra.joint_AP + extra.order_gap + extra.cosine_gap, extra.AP)
    files = m.groupby(FILE + ["seed", "arm"], as_index=False)[cols].mean()
    seeds = files.groupby(PANEL + ["arm", "seed"], as_index=False)[cols].mean()
    diff = paired(files, FILE + ["seed"], cols, pairs)
    effects = diff.groupby(PANEL + ["seed", "comparison"], as_index=False)[cols].mean()
    summary = summarize(effects, PANEL + ["comparison"], cols, True)
    pair_ap = summary.merge(
        f("ap_intervals")
        .query("seed=='mean'")
        .rename(columns={"statistic": "comparison"}),
        on=PANEL + ["comparison"],
        validate="one_to_one",
    )
    assert len(pair_ap) == comparisons
    check(pair_ap.AP_x, pair_ap.AP_y)
    per = rank_counts(
        events(f("events_seed"), f("rank_parts"), pairs, archived_mae="G-M0"), m
    )
    es, cases = event_summary(per)
    merged = summary.merge(
        es.query("duration=='all'"), on=PANEL + ["comparison"], validate="one_to_one"
    )
    assert len(merged) == comparisons
    check(merged.AP, merged.macro_AP_change)
    check(merged.read_AP, merged.macro_read_change)
    files2 = diff[diff.domain.isin(["SMD", "SKAB"])]
    units = summarize(files2, FILE + ["comparison"], M, True)
    costs = scores[scores.arm != "G-M0"].copy()
    costs["windows"] = costs.stop - costs.start
    costs = costs.groupby(["arm", "seed"], as_index=False).agg(
        windows=("windows", "sum"),
        seconds=("seconds", "sum"),
        peak=("peak_bytes", "max"),
        max_error=("error", "max"),
    )
    assert costs.windows.nunique() == 1
    prior = root.parent / "conditional_denoising"
    old = read(prior, "main").query("arm=='O-DN'")
    write(root, "history", old[PANEL + ["arm", *M]].assign(parent="Time-Base-S"))
    checked(
        read(prior, "main").query("arm=='Generic'").assign(arm="G-M0"),
        summarize(seeds, PANEL + ["arm"], cols).query("arm=='G-M0'"),
        PANEL + ["arm"],
        M,
    )
    write(root, "own_by_device", files.loc[files.domain.isin(["SKAB", "SMD"])].copy())
    tables = dict(
        by_file=files,
        by_seed=seeds,
        main=summarize(seeds, PANEL + ["arm"], cols),
        effects=effects,
        paired=summary,
        events=per,
        event_summary=es,
        cases=cases,
        device_seed=files2,
        devices=units.query("domain=='SMD'"),
        skab_files=units.query("domain=='SKAB'"),
        device_summary=file_spread(units, M),
        device_spread_seed=file_spread(files2, M, True),
        cost=costs.assign(speed=costs.windows / costs.seconds),
        **aggregate_risks(f("levels"), pairs),
    )
    for name, table in tables.items():
        write(root, name, table)
    print(
        "279 historical public and QUERY metrics, all paired AP intervals and event decompositions verified"
    )


def main(root, opts):
    if "real" not in opts:
        controlled(
            root, arms=ARMS, lineage_check=lineage, prior_rows=None, compare=contrasts
        )
    if "controls" not in opts:
        public(root)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
