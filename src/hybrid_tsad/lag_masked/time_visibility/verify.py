"""Cross-check released tables against the prior release, without private data."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np


def read(folder, name):
    return pd.read_csv(folder / (name + ".csv"), float_precision="round_trip")


def index(out, dest):
    for name, path in [("trained", "complete"), ("trained_checks", "checks")]:
        df = pd.concat([read(f, path) for f in sorted((out / "trained").glob("*20??"))])
        df.to_csv(dest / (name + ".csv"), index=False, lineterminator="\n")
    for p in (out / "meta").glob("*.csv"):
        (dest / p.name).write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))


def verify(root, controlled=False):
    def f(k):
        return read(root, k)

    stage = f("training")
    assert len(stage) == 4 and stage.checkpoint.nunique() == 4
    assert stage.parent.nunique() == 4 and (stage.steps == 2000).all()
    assert len(f("cpu_replay")) == 8 and f("cpu_replay").error.max() < 2e-5
    for name, field in [("trained", "checkpoint"), ("frozen", "reference")]:
        v = f(name).merge(stage, on=["kind", "seed"], validate="many_to_one")
        assert len(v) == 24 and (v.model == v[field]).all()
    checks = pd.concat([f("checks"), f("trained_checks")])
    assert len(checks) == 16 and checks.model.nunique() == 8
    assert checks.hidden.max() == 0 and checks.relative.max() < 1e-4
    assert len(f("curves")) == 4 * 21
    g = f("gate").query('kind=="real"')
    assert g.delta_auc.mean() >= 0.005 and (g.delta_auc > 0).sum() >= 2
    assert (g[["delta_gEL", "delta_hEL", "delta_gLE", "delta_hLE"]] > 0).all().all()
    ledger = pd.read_csv(root / "ledger.csv.gz")
    assert len(ledger) == (5 * 3 + 6) * 2 * 6 * 3 * 96
    for prefix, key, main in [("g", "Br", 1), ("h", "As", -1)]:
        for sign, d in [(1, "EL"), (-1, "LE")]:
            np.testing.assert_allclose(
                ledger[prefix + d], ledger.D + sign * main * ledger[key], atol=1e-12
            )
    for p in root.glob("*_views.csv.gz"):
        a = pd.read_csv(p)
        assert len(a) == 4 * 6 * 3 * 96 * 5
        assert (
            a.loc[a.arm.isin(["Frozen", "Candidate"]), ["actual_end", "actual_legal"]]
            .eq(1)
            .all()
            .all()
        )
        for cell in ("EE", "LL", "EL", "LE"):
            np.testing.assert_allclose(
                a[cell + "_abs"] + a[cell + "_cosine"], a[cell + "_score"], atol=2e-6
            )
            np.testing.assert_allclose(
                a[cell + "_system_abs"] + a[cell + "_system_cosine"],
                a[cell + "_system"],
                atol=2e-6,
            )
        assert (a.actual_end <= a.actual_legal).all()
    print("controlled", len(ledger), "gradient and isolation cases", len(checks))
    if controlled:
        return
    prev = root.parent / "balanced_interaction"
    keys = ["domain", "panel", "file", "task", "seed", "lo", "hi", "n", "positives"]
    cols = [
        "AP",
        "ROC_AUC",
        "VUS_PR",
        "VUS_ROC",
        "tpr5",
        "fpr",
        "tpr",
        "cut",
        "own_AP",
        "joint_AP",
    ]
    met = f("metrics")
    cmp = met.query("arm=='Normal'").merge(
        read(prev, "metrics").query("arm=='Normal'"), on=keys, validate="one_to_one"
    )
    assert len(cmp) == 279 and len(met) == 1116
    for col in cols:
        np.testing.assert_allclose(cmp[col + "_x"], cmp[col + "_y"], atol=1e-10, rtol=0)
    d = f("scores")
    assert d.source.eq("archived").equals(d.arm.eq("Normal"))
    ranges = met.query("arm=='Normal' and seed==2025")
    shared = ranges.query("panel=='public'").merge(
        ranges.query("panel=='query'"), on="task", validate="one_to_one"
    )
    assert (
        len(shared) == 29
        and (shared.lo_x < shared.hi_y).all()
        and (shared.lo_y < shared.hi_x).all()
    )
    levels = f("levels")
    scope = (
        levels[levels["count"] > 0]
        .groupby(
            ["domain", "panel", "group", "arm", "seed"],
            as_index=False,
        )
        .agg(
            files=("file", "nunique"),
            segments=("task", "nunique"),
            points=("count", "sum"),
        )
    )
    scope.to_csv(root / "risk_counts.csv", index=False, lineterminator="\n")
    assert len(d) == 864 and d.model.nunique() == 6
    for a, b in [("Normal", "Frozen"), ("Candidate", "Reverse")]:
        u = d[d.arm.isin([a, b])].groupby(["seed", "task", "start", "stop", "input"])
        assert len(u) == 216 and u.size().eq(2).all() and u.model.nunique().eq(1).all()
    for v in stage.query("kind=='real'").itertuples():
        for arm, key in [
            ("Normal", v.reference),
            ("Frozen", v.reference),
            ("Reverse", v.checkpoint),
            ("Candidate", v.checkpoint),
        ]:
            assert set(d.query("seed==@v.seed and arm==@arm").model) == {key}
    assert len(f("devices")) == 2 * 28 * 5
    assert len(f("skab_files")) == 33 * 5
    k = ["domain", "panel", "comparison"]
    pair = f("paired")
    block = (
        f("ap_intervals")
        .query("seed=='mean'")
        .rename(columns={"statistic": "comparison"})
    )
    audit = pair.merge(block, on=k, validate="one_to_one")
    assert len(audit) == 30
    np.testing.assert_allclose(audit.AP_x, audit.AP_y, atol=1e-10, rtol=0)
    print(
        "matched",
        len(cmp),
        "old Normal metrics,",
        len(d),
        "score shards,",
        len(audit),
        "AP block contrasts",
    )
    d["windows"] = d.stop - d.start

    def group(cols):
        ans = d.groupby(cols, as_index=False).agg(
            shards=("seconds", "size"),
            windows=("windows", "sum"),
            seconds=("seconds", "sum"),
            peak_bytes=("peak_bytes", "max"),
            check_error=("error", "max"),
        )
        ans["speed"] = ans.windows / ans.seconds
        return ans

    group(["arm", "seed"]).to_csv(root / "cost.csv", index=False, lineterminator="\n")
    group(["arm", "task"]).to_csv(
        root / "cost_task.csv", index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) > 2:
        index(Path(sys.argv[2]), root)
    verify(root, "--controlled" in sys.argv)
