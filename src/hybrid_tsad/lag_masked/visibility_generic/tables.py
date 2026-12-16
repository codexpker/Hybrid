"""Rebuild public, event, file and controlled interactions from the exported tables."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from ..time_generic_attribution.tables import (
    M,
    READ,
    DIAG,
    PANEL,
    FILE,
    RECORD,
    summarize,
)
from ..time_visibility.tables import evaluate
from ..balanced_interaction.tables import file_spread
from .design import ARMS, PAIRS, HISTORY, contrasts


def read(root, name):
    return pd.read_csv(root / (name + ".csv"), float_precision="round_trip")


def write(root, name, data):
    data.to_csv(root / (name + ".csv"), index=False, lineterminator="\n")
    return data


def cells(v, keys, columns, arms=ARMS, compare=contrasts):
    indexed = v.set_index(keys + ["arm"])[columns].sort_index()
    assert indexed.index.is_unique
    tab = {a: indexed.xs(a, level="arm") for a in arms}
    assert all(t.index.equals(tab[arms[0]].index) for t in tab.values())
    return pd.concat(
        [s.assign(comparison=k) for k, s in compare(tab).items()]
    ).reset_index()


def checked(old, current, index, metrics):
    a = old.set_index(index)[metrics].sort_index()
    b = current.set_index(index)[metrics].sort_index()
    assert a.index.is_unique and a.index.equals(b.index), (len(a), len(b))
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    return len(a)


def normal_history(root, name):
    v = read(root.parent / "time_visibility", name)
    return v[v.arm.isin(["Normal", "Candidate"])].replace(
        {"arm": {"Normal": "M-N", "Candidate": "O-N"}}
    )


def lineage(root):
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    cfg = {(r["kind"], int(r["seed"])): r for r in plan["parents"]}
    train = read(root, "training")
    checks = read(root, "checks")
    hidden = read(root, "isolation")
    banks = read(root, "controlled_banks")
    assert (
        len(train) == 8
        and train.checkpoint.nunique() == 8
        and train.code.nunique() == 1
    )
    assert len(hidden) == 16 and hidden.hidden.eq(0).all()
    assert len(checks) == 14 and checks.relative.max() < 1e-4
    assert checks.vs_old.gt(0).equals(checks.arm.eq("O-G"))
    assert train.cpu_check.max() < 2e-5 and train.steps.eq(plan["steps"]).all()
    assert train.groupby(["kind", "seed"]).stream.nunique().eq(1).all()
    assert len(banks) == 96
    for v in train.itertuples():
        z = cfg[v.kind, v.seed]
        assert v.parent == z["sha256"] and v.plan == z["plan"]
        assert v.reference == z["opened" if v.arm == "O-G" else "masked"]
        assert v.pairs.split("|") == plan["fit"][v.kind]
        a = banks[(banks.kind == v.kind) & (banks.seed == v.seed)]
        for name, sha in [(v.arm, v.checkpoint), (v.arm[0] + "-N", v.reference)]:
            part = a[a.arm == name]
            assert (
                len(part) == 6
                and set(part.model) == {sha}
                and set(part.k) == set(range(6))
            )
    keys = ["kind", "seed", "arm"]
    probes = read(root, "probes").groupby(keys)
    assert probes.size().eq(8).all()
    np.testing.assert_allclose(
        probes.ratio.median(), train.set_index(keys).sort_index().weight, rtol=1e-14
    )
    x = pd.read_csv(root / "quartets.csv.gz", float_precision="round_trip")
    # CSV stores shortest round-tripping float32 cell scores. Differences use float64.
    x[["EE", "LL", "EL", "LE"]] = (
        x[["EE", "LL", "EL", "LE"]].astype("float32").astype("float64")
    )
    np.testing.assert_allclose((x.EL + x.LE - x.EE - x.LL) / 2, x.D, atol=1e-12)
    np.testing.assert_allclose(x.D + x.Br, x.gEL, atol=1e-12)
    np.testing.assert_allclose(x.D + x.As, x.hLE, atol=1e-12)
    keys += ["lag", "noise", "bank", "level"]
    assert not x.duplicated(keys + ["id"]).any()
    v = x.groupby(keys).D
    assert len(v) == 1152 and v.size().eq(96).all()
    np.testing.assert_allclose(
        v.mean(), read(root, "pulse").set_index(keys).sort_index().D_mean, atol=1e-12
    )
    print(len(x), "paired controlled rows and eight trajectories verified")


def controlled(
    root,
    *,
    arms=ARMS,
    lineage_check=lineage,
    prior_rows=normal_history,
    prior_intervals=None,
    compare=contrasts,
):
    lineage_check(root)

    def f(key):
        return read(root, key)

    old = prior_rows(root, "controlled") if prior_rows is not None else None
    raw = f("controls")
    metrics = ["auc", "ap", "normal", "edited", "gap"]
    if old is not None:
        n = checked(
            old,
            raw[raw.arm.isin(arms[:2])],
            ["kind", "seed", "arm", "lag", "noise", "bank", "level", "task", "direction"],
            metrics,
        )
        print("historical control rows", n)
    for name, source, groups, cols in [
        ("mechanism", raw, ["kind", "level", "task", "direction"], metrics),
        ("factorial", f("pulse"), ["kind", "level"], list(f("pulse").columns[7:])),
        ("responses", f("response"), ["kind", "position", "prior"], ["slope", "rmse"]),
        (
            "timing_layers",
            f("pulse"),
            ["kind", "level", "lag", "noise"],
            ["auc", "gEL", "gLE", "hEL", "hLE", "D_mean", "both_g", "both_h"],
        ),
    ]:
        agg = source.groupby(groups + ["seed", "arm"], as_index=False)[cols].mean()
        d = cells(agg, groups + ["seed"], cols, arms, compare)
        mix = pd.concat([agg.rename(columns={"arm": "comparison"}), d])
        write(root, name + "_seed", mix)
        g = mix.groupby(groups + ["comparison"])
        means = (
            g[cols]
            .mean()
            .join(g[cols].std().add_suffix("_sd"))
            .join(g.size().rename("seeds"))
        )
        if "auc" in cols:
            means["auc_positive"] = g.auc.apply(lambda v: int(v.gt(0).sum()))
        write(root, name, means.reset_index())
    x = f("mechanism").query("level=='system'")
    z = f("background_intervals")
    match = x.merge(
        z, on=["kind", "task", "direction", "comparison"], validate="one_to_one"
    )
    assert (
        len(match) == len(z) == 9 * raw.kind.nunique() * (len(arms) + len(compare(dict.fromkeys(arms, 0))))
    )
    np.testing.assert_allclose(match.auc_x, match.auc_y, atol=1e-10)
    if old is None:
        prior = None
    elif prior_intervals is None:
        prior = read(root.parent / "time_visibility", "intervals")
        prior = prior[prior.comparison.isin(["Normal", "Candidate"])].replace(
            {"comparison": {"Normal": "M-N", "Candidate": "O-N"}}
        )
    else:
        prior = prior_intervals
    if prior is not None:
        checked(
            prior,
            z[z.comparison.isin(arms[:2])],
            ["kind", "task", "direction", "comparison"],
            ["auc", "lo", "hi"],
        )
    v = f("components")
    keys = ["kind", "arm", "group", "field"]
    names = ["D", "Br", "As", "gEL", "gLE", "hEL", "hLE"]
    sums = v[names].multiply(v.n, axis=0).groupby([v[k] for k in keys]).sum()
    write(
        root, "component_means", sums.div(v.groupby(keys).n.sum(), axis=0).reset_index()
    )
    print(
        "verified",
        len(match),
        "paired AUC estimates",
    )


def public(
    root,
    *,
    arms=ARMS,
    pairs=PAIRS,
    history=HISTORY,
    prior_rows=normal_history,
    compare=contrasts,
    include_interaction=True,
):
    n_models = len(arms) * 3

    def f(name):
        return read(root, name)

    frames = evaluate(root, pairs, history, len(arms))
    m = f("metrics")
    n = checked(
        prior_rows(root, "metrics"),
        m[m.arm.isin(arms[:2])],
        RECORD + ["arm", "seed", "lo", "hi", "positives", "n"],
        M + READ + ["cut"],
    )
    assert n == 558
    scores = f("scores")
    hist = prior_rows(root, "scores")
    reuse = scores[scores.arm.isin(arms[:2])]
    ids = ["seed", "arm", "model", "input", "task", "start", "stop", "sha256"]
    assert len(reuse) == len(hist) == 432 and set(map(tuple, hist[ids].values)) == set(
        map(tuple, reuse[ids].values)
    )
    cuts = f("normal").set_index(["arm", "seed"])
    assert len(cuts) == n_models and cuts.n.eq(510).all()
    np.testing.assert_allclose(
        m.cut,
        cuts.loc[pd.MultiIndex.from_frame(m[["arm", "seed"]]), "threshold"],
        atol=1e-12,
    )
    assert len(scores) == 72 * n_models and scores.model.nunique() == n_models
    assert scores.source.eq("archived").equals(scores.arm.isin(arms[:2]))
    assert scores.groupby(["task", "start", "stop", "input"]).size().eq(n_models).all()
    for a in f("training").query("kind=='real'").itertuples():
        for k, sha in [(a.arm, a.checkpoint), (a.arm[:2] + "N", a.reference)]:
            assert set(scores[(scores.seed == a.seed) & (scores.arm == k)].model) == {
                sha
            }
    scores["windows"] = scores.stop - scores.start
    cost = scores.groupby(["arm", "seed"], as_index=False).agg(
        windows=("windows", "sum"),
        seconds=("seconds", "sum"),
        peak=("peak_bytes", "max"),
        max_error=("error", "max"),
    )
    write(root, "cost", cost.assign(speed=cost.windows / cost.seconds))
    v = frames["by_file"]
    paired = cells(v, FILE + ["seed"], M + READ, arms, compare)
    effects = paired.groupby(PANEL + ["seed", "comparison"], as_index=False)[
        M + READ
    ].mean()
    table = summarize(effects, PANEL + ["comparison"], M + READ, True)
    write(root, "effects", effects)
    write(root, "paired", table)
    check = f("ap_intervals").query("seed=='mean'")
    a = table.merge(
        check.rename(columns={"statistic": "comparison"}),
        on=PANEL + ["comparison"],
        validate="one_to_one",
    )
    assert len(a) == 6 * (len(pairs) + int(include_interaction))
    np.testing.assert_allclose(a.AP_x, a.AP_y, atol=1e-10)
    files = paired[paired.domain.isin(["SMD", "SKAB"])]
    units = summarize(files, FILE + ["comparison"], M, True)
    write(root, "device_seed", files)
    write(root, "devices", units[units.domain.eq("SMD")])
    write(root, "skab_files", units[units.domain.eq("SKAB")])
    write(root, "device_summary", file_spread(units, M))
    write(root, "device_spread_seed", file_spread(files, M, True))
    levels = f("levels")
    levels = levels.loc[levels["count"] > 0]
    scope = levels.groupby(PANEL + ["group", "arm", "seed"], as_index=False).agg(
        files=("file", "nunique"), segments=("task", "nunique"), points=("count", "sum")
    )
    write(root, "risk_counts", scope)
    common = levels.groupby(RECORD + ["seed", "arm"]).group.nunique().eq(3)
    join = levels.merge(
        common[common].rename("complete").reset_index(), on=RECORD + ["arm", "seed"]
    )
    for data, key in [(levels, "risk"), (join, "common_risk")]:
        byfile = data.groupby(FILE + ["arm", "seed", "group"], as_index=False)[
            DIAG
        ].mean()
        mean = byfile.groupby(PANEL + ["arm", "seed", "group"], as_index=False)[
            DIAG
        ].mean()
        write(
            root,
            key,
            mean.groupby(PANEL + ["arm", "group"], as_index=False)[DIAG].mean(),
        )
        delta = cells(mean, PANEL + ["seed", "group"], DIAG, arms, compare)
        write(root, key + "_seed", delta)
        write(
            root,
            key + "_effects",
            delta.groupby(PANEL + ["comparison", "group"], as_index=False)[DIAG].mean(),
        )
    if not include_interaction:
        print(n, "archived metric rows and paired block effects verified")
        return
    events = frames["events"]
    index = RECORD + ["start", "stop", "length"]
    h = events.set_index(index + ["comparison"]).sort_index()
    cols = [
        k
        for k in h
        if k.startswith("delta_")
        or k in ("normal_side", "event_side", "macro_AP_change", "macro_read_change")
    ]
    interaction = (
        h.xs("O-G-O-N", level="comparison")[cols]
        - h.xs("M-G-M-N", level="comparison")[cols]
    ).reset_index()
    write(root, "event_interaction", interaction)
    total = interaction.groupby(PANEL).macro_AP_change.sum()
    np.testing.assert_allclose(
        total,
        table.query("comparison=='I'").set_index(PANEL).sort_index().AP,
        atol=1e-10,
    )
    print(
        n,
        "old metrics,",
        len(interaction),
        "event contributions and all block estimates verified",
    )


if __name__ == "__main__":
    d = Path(sys.argv[1])
    if "real" not in sys.argv:
        controlled(d)
    if "controls" not in sys.argv:
        public(d)
