"""Offline validation independent of GPU data. --history verifies the source snapshot and prior rows."""

import argparse
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .design import DOC, PROTOCOL, SEEDS, info, MAPPING, records
from .contrasts import CONTRASTS, ORDER
from .tables import FILE, CELL, M, PANEL, RECORD, check, load, tables

KEY = ["kind", *CELL, "seed"]


def launch(root):
    """Reconstruct the package hash without changing the working copy or executing old sources."""
    spec = info(root / "launch.json")
    files = {r["module"]: r["sha256"] for r in records(root / "launch_sources.csv")}
    assert len(files) == spec["files"] == 218
    assert (
        pd.read_csv(root / "assets.csv")
        .query("status=='new'")
        .code.eq(spec["code"])
        .all()
    )
    base = Path("src/hybrid_tsad/lag_masked")
    prefix = base.as_posix() + "/"
    sha = spec["snapshot"]
    names = (
        subprocess.check_output(
            ["git", "ls-tree", "--name-only", "-r", sha, "--", prefix]
        )
        .decode()
        .splitlines()
    )
    assert {p[len(prefix) :] for p in names if p.endswith(".py")} == set(files) | {
        spec["omitted"]
    }
    paths = sorted(files, key=lambda p: tuple(p.split("/")))
    revisions = [
        (spec["alternate_rev"] if p == spec["alternate_file"] else sha)
        + ":"
        + prefix
        + p
        for p in paths
    ]
    result = subprocess.check_output(
        ["git", "cat-file", "--batch"], input=("\n".join(revisions) + "\n").encode()
    )
    code = hashlib.sha256()
    for p in paths:
        header, rest = result.split(b"\n", 1)
        obj, t, n = header.split()
        assert t == b"blob"
        text, result = rest[: int(n)], rest[int(n) + 1 :]
        text = text.replace(b"\r\n", b"\n")
        if p == spec["edited_file"]:
            lines = text.decode().splitlines(keepends=True)
            for i, j, new in reversed(
                spec["replacements_in_original_zero_based_lines"]
            ):
                lines[i:j] = new
            text = "".join(lines).encode()
        assert hashlib.sha256(text).hexdigest() == files[p], p
        code.update(p.encode() + b"\0" + text)
    assert code.hexdigest() == spec["code"] and not result
    print("Training snapshot", code.hexdigest())


def endpoints(root):
    assert info(root / "config.json") == PROTOCOL
    assets = load(root, "assets")
    plan = load(root, "planned")
    assert len(assets) == 16 and assets.sha256.nunique() == 16
    assert assets.parent_sha.nunique() == 8 and assets.steps.eq(2000).all()
    assert assets.groupby(["kind", "seed"]).plan.nunique().eq(1).all()
    for p in ["parent_sha", "plan", "mask", "optimizer", "mode"]:
        assert (
            assets.groupby(["kind", "representation", "seed"])[p].nunique().eq(1).all()
        )
    pd.testing.assert_frame_equal(
        assets[[*KEY, "parent_sha", "path", "plan", "status"]],
        plan[[*KEY, "parent_sha", "path", "plan", "status"]],
    )
    n = assets.status.eq("new")
    assert n.sum() == 4 and np.array_equal(
        n, assets.representation.eq("Time") & assets.objective.eq("Base")
    )
    assert plan[n].sha256.isna().all() and plan[~n].sha256.equals(assets[~n].sha256)
    assert (assets.weight.gt(0) == assets.objective.eq("Generic")).all()
    assert (
        assets.model_type == "innovation_" + assets.representation.map(MAPPING)
    ).all()
    assert assets.first_normal_diff.max() <= 1e-6
    checks = load(root, "checks")
    assert len(checks) == 4
    for a, b in [("grad", "reference_grad"), ("step_norm", "reference_step")]:
        assert checks[a].min() > 0
        np.testing.assert_allclose(checks[a], checks[b], atol=2e-6, rtol=1e-4)
    assert checks.max_loss_error.max() <= 1e-6
    inf = load(root, "inference")
    assert (
        len(inf) == 16
        and set(inf.sha256) == set(assets.sha256)
        and inf.windows.eq(3).all()
    )
    assert inf.max_abs_error.max() < 2e-5
    curves = load(root, "training")
    assert len(curves) == 16 * 21 and curves.groupby(KEY).step.nunique().eq(21).all()
    assert curves.aux_loss.notna().equals(curves.objective.eq("Generic"))
    assert np.isfinite(curves.grad).all()
    for kind, f in assets.groupby("kind"):
        assert set(f.seed) == (set(SEEDS) if kind == "real" else {2025})
    print(
        "Checkpoints",
        len(assets),
        "new",
        n.sum(),
        "inference max error",
        inf.max_abs_error.max(),
    )


def synthetic(root):
    strata = load(root, "mechanism_strata")
    absolute = load(root, "mechanisms")
    changes = load(root, "mechanism_effects")
    banks = load(root, "synthetic_banks")
    assert (len(strata), len(absolute), len(changes), len(banks)) == (
        1440,
        144,
        180,
        24,
    )
    assert len(load(root, "response")) == 24
    ids = load(root, "assets").query("kind=='syn'").set_index(CELL).sha256
    assert set(banks.model) == set(ids)
    assert all(
        z.model == ids.loc[z.representation, z.objective] for z in banks.itertuples()
    )
    keys = ["task", "direction", "read", "level"]
    ms = ["auc", "ap", "fpr", "tpr", "net", "tpr5", "gap"]
    assert strata.seed.eq(2025).all() and absolute.seed.eq(2025).all()
    assert set(strata.noise) == {0.04, 0.4} and set(strata.lag) == {4, 8, 16}
    # The stored channel scores were FP32. Restore their precision before pooling.
    # The optional four-cell field was promoted on concatenation with missing rows.
    strata["gap"] = strata.gap.astype(np.float32)
    strata["interaction4"] = strata.interaction4.astype(np.float32).astype(float)
    full = strata.groupby(CELL + keys)[ms + ["interaction4"]].mean().sort_index()
    check(full, absolute.set_index(CELL + keys)[ms + ["interaction4"]].sort_index())
    res = full[ms].astype(float)
    assert strata.n_background.eq(np.where(strata.task.eq("weak"), 1024, 96)).all()
    for c, b in CONTRASTS.items():
        expected = sum(
            res.xs(model, level=CELL) * k for model, k in zip(ORDER, b, strict=True)
        )
        compare = changes[changes.comparison == c].set_index(keys)[ms].sort_index()
        check(expected, compare)
    for frame in [absolute, changes]:
        assert frame.auc_lo.le(frame.auc_hi).all()
        check(frame.tpr - frame.fpr, frame.net)
    print("Mechanisms", len(absolute), "paired changes", len(changes))


def historical_rows(root):
    base = root.parent
    z = load(root, "metrics")
    v = z.groupby(FILE + CELL + ["seed"])[M].mean().sort_index().reset_index()
    prev = load(base / "generic_structure", "units")
    prev = prev[(prev["mode"].isin(["Time", "FrFT"])) & (prev.stage == "G")].rename(
        columns={"mode": "representation"}
    )
    prev = prev.assign(objective="Generic", panel="public")
    old = load(base / "correspondence/repeat", "units")
    old = old[old.tag.isin(["BaseS", "GenericS"])].assign(representation="FrFT")
    old["objective"] = old.tag.str[:-1]
    keys = FILE + CELL + ["seed"]
    for sample, n in ((prev, 378), (old, 384)):
        assert len(sample) == n
        saved = sample.set_index(keys)[M[:5]]
        check(v.set_index(keys).loc[saved.index, M[:5]], saved)
    query = (
        load(base / "time_adapt", "metrics")
        .query("stage=='S'")
        .set_index(["task", "seed"])
    )
    q = z.query(
        "representation=='Time' and objective=='Generic' and panel=='query'"
    ).set_index(["task", "seed"])
    assert len(q) == len(query) == 87
    cols = [*M[:5], "own_AP", "joint_AP", "read_AP", "events", "points", "positives"]
    check(q.rename(columns={"n": "points"}).loc[query.index, cols], query[cols])
    print("Archived rows matched", len(prev), len(old), len(query))


def real(root):
    scores = load(root, "scores")
    metrics = load(root, "metrics")
    sources = load(root, "normal")
    segments = load(root, "segments")
    assert len(scores) == 947 and scores.sha256.nunique() == 947
    assert len(segments) == 78 and segments.status.value_counts().to_dict() == {
        "shorter than window": 41,
        "ranked": 34,
        "single class": 3,
    }
    assert len(sources) == 12 and sources.n.eq(510).all()
    fresh = scores[scores.source.eq("new")]
    assert len(fresh) == 216 and fresh.groupby("seed").size().eq(72).all()
    assert (
        fresh["error"].notna().all()
        and (fresh.stop - fresh.start).groupby(fresh.seed).sum().nunique() == 1
    )
    trained = (
        load(root, "assets").query("kind=='real'").set_index(CELL + ["seed"]).sha256
    )
    assert all(
        r.model == trained.loc[r.representation, r.objective, r.seed]
        for r in scores.itertuples()
    )
    assert set(sources.model) == set(trained)
    assert len(metrics) == 1116 and metrics.metric_source.value_counts().to_dict() == {
        "archived": 669,
        "new": 447,
    }
    assert metrics.groupby(PANEL).task.nunique().to_dict() == {
        ("PSM", "public"): 1,
        ("SWAT", "public"): 1,
        ("SMD", "public"): 28,
        ("SKAB", "public"): 34,
        ("PSM", "query"): 1,
        ("SMD", "query"): 28,
    }
    assert metrics.n.eq(metrics.hi - metrics.lo).all()
    check(metrics.read_AP, metrics.joint_AP - metrics.own_AP)
    extra = metrics.query("representation=='Time' and panel=='query'")
    assert (
        len(extra) == 174
        and extra.direct_AP.notna().all()
        and metrics.direct_AP.notna().sum() == 174
    )
    check(extra.AP, extra.own_AP + extra.read_AP + extra.order_gap + extra.cosine_gap)
    rows = load(root, "events_seed")
    ids = RECORD + CELL + ["seed"]
    assert set(rows.query("panel=='query' and domain=='PSM'").groupby(ids).size()) == {
        50
    }
    assert rows.length.eq(rows.stop - rows.start).all()
    check(rows.read_rank, rows.read_event_side + rows.read_normal_side)
    w = rows.assign(
        weighted_rank=rows["rank"] * rows.length, weighted_hit=rows.hit * rows.length
    )
    g = w.groupby(ids)
    sums = g[["ap_part", "read_part", "length", "weighted_rank", "weighted_hit"]].sum()
    ref = metrics.set_index(ids).sort_index()
    assert ref.index.equals(sums.index)
    check(ref.positives, sums.length)
    check(ref.events, g.size())
    check(ref.AP, sums.ap_part)
    check(ref.read_AP, sums.read_part)
    check(ref.ROC_AUC, sums.weighted_rank / sums.length)
    check(ref.tpr, sums.weighted_hit / sums.length)
    curves = load(root, "ap_intervals")
    assert len(curves) == 216
    for label, headers, column in [
        ("main", CELL, None),
        ("paired", ["comparison"], "comparison"),
    ]:
        estimates = load(root, label)
        per = load(root, "by_seed" if label == "main" else "effects")
        for df in (estimates, per):
            for r in df.itertuples():
                key = (
                    getattr(r, column)
                    if column
                    else "level/" + r.representation + "-" + r.objective
                )
                s = curves[
                    (curves.domain == r.domain)
                    & (curves.panel == r.panel)
                    & (curves.statistic == key)
                    & (curves.seed == str(getattr(r, "seed", "mean")))
                ]
                assert len(s) == 1
                check(s.AP.values, r.AP)
        # Each row a within-seed paired statistic; sample SD uses two degrees of freedom.
        expected = per.groupby(PANEL + headers).AP.std()
        check(expected, estimates.set_index(PANEL + headers).sort_index().AP_std)
    for k, df in tables(root).items():
        result = load(root, k)
        pd.testing.assert_frame_equal(
            result, df.reset_index(drop=True), rtol=0, atol=1e-10, check_dtype=False
        )
    print(
        "Recomputed all paired summaries,",
        len(metrics),
        "axes and states,",
        len(rows),
        "seed/event cells",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=DOC)
    p.add_argument(
        "--history",
        action="store_true",
        help="Also check git source snapshots and previous sibling directories",
    )
    a = p.parse_args()
    endpoints(a.dir)
    synthetic(a.dir)
    real(a.dir)
    if a.history:
        historical_rows(a.dir)
        launch(a.dir)
    print("Verified.")


if __name__ == "__main__":
    main()
