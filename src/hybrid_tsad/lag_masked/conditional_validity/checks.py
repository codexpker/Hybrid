"""Independent brute-force subchecks of all plans and full-panel identities."""

from pathlib import Path

import numpy as np
import pandas as pd

from .common import OLD, PLAN, PUB, WIDTHS, axis, close, table, tasks


def check_plans():
    checks = []
    for task in tasks():
        with np.load(PLAN / f"{task}.npz") as m:
            cov = m["cov"]
            t = int(m["start"])
        for panel in axis(task)[2]:
            with np.load(PLAN / f"{task}_{panel}.npz") as f:
                a, b = f["bounds"]
                i, j = f["case"], f["ctl"]
                normal = f["clean"]
                z = cov / f["scale"]
                assert (
                    (a <= i).all()
                    and (i < b).all()
                    and (a <= normal).all()
                    and (normal < b).all()
                )
                assert not np.isin(i, normal).any()
                keep = j >= 0
                assert (
                    np.isin(j[keep], normal).all()
                    and (np.abs(j[keep] - i[keep]) >= 192).all()
                )
                # Evenly spaced cases plus the primary width boundary, including unmatched cases.
                ix = np.unique(
                    np.r_[
                        np.linspace(0, len(i) - 1, 23, dtype=int),
                        np.argmin(np.abs(f["dist"] - 0.5)),
                        np.argmin(np.abs(f["dist"] - 0.25)),
                    ]
                )
                for r in ix:
                    pool = normal[np.abs(normal - i[r]) >= 192]
                    dif = z[pool - t] - z[i[r] - t]
                    metric = np.max(np.abs(dif), axis=1)
                    best = metric.min(initial=np.inf)
                    if best > max(WIDTHS):
                        assert j[r] == -1
                    else:
                        tied = metric == best
                        expected = pool[tied][np.argmin(np.sum(dif[tied] ** 2, axis=1))]
                        assert j[r] == expected
                        close(best, f["dist"][r])
                checks.append(
                    dict(
                        task=task,
                        panel=panel,
                        n_checked=len(ix),
                        all_eligible_pairs=keep.sum(),
                    )
                )
    table("plan_checks", checks)


def check_tables(doc=PUB, legacy=OLD):
    def read(root, name):
        return pd.read_csv(Path(root) / (name + ".csv"), float_precision="round_trip")

    reference = Path(legacy) / "main.csv"
    if reference.exists():
        old = read(legacy, "main")
        full = read(doc, "full")
        m = old.merge(full, on=["domain", "panel", "method"], validate="one_to_one")
        assert len(m) == len(full) == 28
        # The legacy paper table also lists independent structures and whole-model adaptation.
        assert set(old.method) - set(full.method) == {
            "FrFT",
            "Own",
            "S",
            "U0",
            "U1",
            "U2",
            "U3",
            "U4",
            "Z",
        }
        for metric in ("AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5"):
            for stat in ("mean", "std", "min", "max"):
                n = f"{metric}_{stat}"
                close(m[n + "_x"], m[n + "_y"], 1.0e-10)
    ref = read(legacy, "metrics")
    s = read(doc, "distribution")
    actual = s.dropna(subset=["AP"])
    joined = actual.merge(
        ref,
        left_on=["task", "seed", "score", "panel"],
        right_on=["task", "seed", "method", "panel"],
        validate="one_to_one",
    )
    assert len(joined) == len(actual) == 870
    for name in ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "fpr", "tpr", "tpr5", "cut"]:
        close(joined[name + "_x"], joined[name + "_y"], 1.0e-10)
    coverage = read(doc, "coverage")
    case = read(doc, "event_support")
    assert len(coverage) == 116 and len(coverage.task.unique()) == 29
    assert len(case) == (71 + 50 + 322 + 226) * 2
    pairs = read(doc, "event_pairs")
    supported = case.query("n_pairs>0")
    p = supported.merge(
        pairs, on=["task", "panel", "start", "stop", "width"], validate="one_to_one"
    )
    assert len(p) == len(supported) == len(pairs)
    assert (p.pairs == p.n_pairs).all()
    cond = read(doc, "cluster")
    for (domain, panel, width), group in p.groupby(["domain", "panel", "width"]):
        fields = [
            "win_Time",
            "win_end",
            "win_abs",
            "win_sum",
            "win_diff",
            "win_R0",
            "win_Uniform",
            "win_Relation",
            "win_E-S",
        ]
        vs = group.groupby("task")[fields].mean().mean()
        tab = cond[
            (cond.domain == domain)
            & (cond.panel == panel)
            & (cond.width == width)
            & (cond.quantity == "win")
        ].set_index("score")
        for name in fields:
            close(vs[name], tab.loc[name[4:], "value"], 1e-10)
    x = read(doc, "mechanism")
    if (Path(legacy) / "controlled.csv").exists():
        z = read(legacy, "controlled")
        joined = x.merge(
            z,
            left_on=["experiment", "stage", "score"],
            right_on=["experiment", "level", "method"],
        )
        assert len(joined) == 2 * 2 * 6
        close(joined.auc, joined.auc_mean, 1e-10)
    ci = read(doc, "contrasts")
    close(ci.delta_mean, ci.rescued_mean - ci.lost_mean, 1e-10)
    u = read(doc, "matched")
    z = u[u.score.isin(["end", "abs", "sum", "diff"])]
    for k, block in z.groupby(["domain", "panel", "width"]):
        v = u[(u.domain == k[0]) & (u.panel == k[1]) & (u.width == k[2])].set_index(
            "score"
        )
        for field, name in [("equal_term_mean", "Uniform"), ("fit_term_mean", "E-S")]:
            close(
                block[field].sum(),
                v.loc[name, "gap_mean"] - v.loc["Time", "gap_mean"],
                1e-10,
            )
    print("Published metrics, pair recoveries, event weights and contributions agree.")


if __name__ == "__main__":
    check_plans()
    check_tables()
