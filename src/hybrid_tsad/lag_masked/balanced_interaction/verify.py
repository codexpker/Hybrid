"""Offline checks of identities, paired effects, inference and the exported record tables."""

import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from ..time_generic_attribution.tables import load, check, M, FILE, PANEL, RECORD
from ..time_generic_attribution.design import info
from .tables import PAIRS
from .design import DOC, ARMS, SEEDS

SNAPSHOT = "4856e992cb7bd36118f42c2accab3c27412c21b1"
CODE = "435235552b6fd21416e686518585186bd473d1ac94cc2e0416764a67e6991a68"


def normalized(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def history(root):
    prefix = "src/hybrid_tsad/lag_masked/"
    buf = subprocess.check_output(["git", "archive", "--format=zip", SNAPSHOT, prefix])
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        entries = sorted(
            [p for p in z.namelist() if p.endswith(".py")],
            key=lambda s: tuple(s.split("/")),
        )
        h = hashlib.sha256()
        for p in entries:
            h.update(
                p.removeprefix(prefix).encode()
                + b"\0"
                + z.read(p).replace(b"\r\n", b"\n")
            )
        assert h.hexdigest() == CODE and len(entries) == 234
    ref = root.parent / "time_generic_attribution"
    a = load(root, "references")
    assert a.archive_sha.eq(normalized(ref / "metrics.csv")).all()
    prev = load(ref, "main").query("representation=='Time'")
    now = load(root, "main")
    for r in prev.itertuples():
        m = now.loc[
            now.arm.eq(r.objective) & now.domain.eq(r.domain) & now.panel.eq(r.panel)
        ]
        check(m[M].to_numpy()[0], [getattr(r, k) for k in M])
    before = load(ref, "events_seed").query("representation=='Time'")
    after = load(root, "events_seed")
    key = RECORD + ["start", "stop", "length"]
    assert set(map(tuple, before[key].values)) == set(map(tuple, after[key].values))
    print("git snapshot, prior scores and event boundaries OK")


def plans(root):
    p = info(root / "plan.json")
    assert p["base"] == "0c2cdbdd721e37cb8fea260449b589c416c803f1"
    index = load(root, "quartets")
    f = load(root, "proposals")
    assert len(index) == 14160 and int(f.accepted.sum()) == len(index)
    assert (
        (index.t >= 0)
        & (index.t + 192 + index.delta == index.end_exclusive)
        & (index.end_exclusive <= index.record_length)
    ).all()
    assert (index.n >= 16).all() and (index.receiver != index.sender).all()
    assert (index.rho_E * index.rho_L > 0).all() and index[
        ["rho_E", "rho_L"]
    ].abs().min().min() >= 0.3
    assert (index.difference_mse > 1e-6).all() and index.lag.isin(p["lag"]).all()
    assert (index.group == index.q // 2 % 5).all()
    for r in load(root, "exposure").itertuples():
        x = index.loc[index.source.eq(r.source) & index.role.eq(r.role)]
        y = f.loc[f.source.eq(r.source) & f.role.eq(r.role)]
        assert (
            x.q.tolist() == list(range(r.accepted))
            and int(y.proposed.sum()) == r.attempts
        )
        order = np.random.default_rng(r.shuffle).permutation(r.accepted)
        np.testing.assert_array_equal(
            x.delta, np.array(p["offsets"][r.role])[order % 3]
        )
        if r.source == "Synthetic":
            np.testing.assert_array_equal(x.layer, (order // 3) % 6)
            assert (x.t >= 192).all() and (x.record == r.gen_base + x.attempt).all()
        observed = x.groupby(["delta", "receiver"]).size()
        expect = y.set_index(["delta", "receiver"]).accepted
        assert (expect == observed.reindex(expect.index, fill_value=0)).all()
    print("9 frozen banks and 14,160 quartet plans OK")


def endpoints(root):
    df = load(root, "assets")
    weights = load(root, "gradients")
    effects = load(root, "updates")
    curves = load(root, "training")
    verify = load(root, "checks")
    cpu = load(root, "inference")
    assert (
        len(verify) == 7
        and verify[["own_max_D", "own_max_view_D", "own_grad_norm"]].max().max() < 2e-5
    )
    assert verify[["Pair_grad_rel", "Interaction_grad_rel"]].max().max() < 1e-4
    assert len(df) == df.sha256.nunique() == 12 and df.code.eq(CODE).all()
    assert (df.steps == 2000).all() and (df.model_type == "innovation_C").all()
    assert (df.calibration.str.len() == 64).all()
    assert len(curves) == 12 * 21 and len(weights) == 64 and len(effects) == 12
    assert (weights[["encoder", "read", "history", "head"]] > 0).all().all()
    assert set(cpu.model) == set(df.sha256) and cpu.error.max() < 2e-5
    assert load(root, "launch").plan.eq(normalized(root / "plan.json")).all()
    assert load(root, "launch").max_grad.max() < 1e-14
    for parent in info(root / "plan.json")["parents"]:
        kind, seed = parent["kind"], int(parent["seed"])
        f = df[(df.kind == kind) & (df.seed == seed)]
        assert set(f.arm) == set(ARMS) and f.parent.eq(parent["sha256"]).all()
        assert (
            f.plan.eq(parent["plan"]).all()
            and f.first_grad.nunique() == f.calibration.nunique() == 1
        )
        q = curves[(curves.kind == kind) & (curves.seed == seed)]
        assert q.groupby("arm").size().eq(21).all()
        assert (
            q[q.step == 1][["normal"] if kind == "syn" else ["source0", "source1"]]
            .nunique()
            .eq(1)
            .all()
        )
        for a in ARMS[1:]:
            r = weights[
                (weights.kind == kind) & (weights.seed == seed) & (weights.arm == a)
            ]
            assert len(r) == 8
            check(r.ratio.median(), f[f.arm.eq(a)].weight.item())
            np.testing.assert_allclose(
                r.ratio, r.normal / (r.auxiliary + 1e-12), rtol=3e-7
            )
    assert effects[effects.arm != "Normal"].function_mae_vs_normal.gt(0).all()
    print("12 endpoints, one-step checks, 64 gradient records and CPU readbacks OK")


def source(root):
    values = load(root, "source_scores")
    scores = load(root, "source")
    assert (
        len(values) == 42 * 360
        and len(scores) == 42 * 4 * 3
        and len(load(root, "source_banks")) == 12
    )
    check((values.EL + values.LE - values.EE - values.LL) / 2, values.D)
    check(values.held_pair_loss - values.held_interaction_loss, values.jensen_gap)
    assert (values.jensen_gap >= -1e-12).all()
    idx = ["kind", "seed", "arm", "source", "role"]
    base = scores.set_index(idx + ["offset", "direction"]).sort_index()
    for who, v in values.groupby(idx):
        assert len(v) == 360 and v.q.nunique() == 360
        for offset in [0, *sorted(v.delta.unique())]:
            s = v if offset == 0 else v[v.delta.eq(offset)]
            for direction, p, n, g in [
                ("both", ["EE", "LL"], ["EL", "LE"], "D"),
                ("EL-EE", ["EE"], ["EL"], "g_EL"),
                ("LE-LL", ["LL"], ["LE"], "g_LE"),
            ]:
                a = s[p].values.flatten()
                b = s[n].values.flatten()
                r = base.loc[(*who, offset, direction)]
                y = np.r_[np.zeros(len(a)), np.ones(len(b))]
                check(
                    [r.auc, r.ap, r.win, r["mean"], r["median"]],
                    [
                        roc_auc_score(y, np.r_[a, b]),
                        average_precision_score(y, np.r_[a, b]),
                        s[g].gt(0).mean(),
                        s[g].mean(),
                        s[g].median(),
                    ],
                )
    print("Source percentiles, signs, pooled AUC and AP from held-out cell scores OK")


def mechanisms(root):
    d = load(root, "mechanisms")
    strata = load(root, "mechanism_strata")
    scores = load(root, "controlled_banks")
    assert len(d) == 14 * 36 and len(scores) == 14 * 6
    assert len(strata) == 14 * 6 * 5 * 3 * 4
    idx = ["kind", "seed", "arm", "task", "direction", "level", "read"]
    assert not d.duplicated(idx).any()
    assert set(scores[~scores.reused].model) == set(load(root, "assets").sha256)
    assert set(d[d.kind == "syn"].seed) == {2025}
    assert set(d[d.kind == "real"].arm) == set(ARMS)
    check(d.net, d.tpr - d.fpr)
    m = ["auc", "ap", "tpr5", "tpr", "fpr", "gap"]
    # Keep the original score-space subtraction and averaging precision.
    agg = strata.astype({"gap": np.float32}).groupby(idx)[m].mean().sort_index()
    confirmed = d.set_index(idx)[m].sort_index()
    assert agg.index.equals(confirmed.index)
    check(agg, confirmed)
    summary = load(root, "mechanism_summary")
    for r in summary.itertuples():
        a = d[
            (d.kind == r.kind)
            & (d.task == r.task)
            & (d.direction == r.direction)
            & (d.level == r.level)
            & (d["read"] == r.read)
        ]
        first, *rest = r.statistic.split("-")

        def select(arm):
            return a[a.arm.eq(arm)].set_index("seed")[m].sort_index()

        x = select(first)
        if rest:
            x = x - select(rest[0])
        assert len(x) == r.seeds
        check(x.mean(0), [getattr(r, k) for k in m])
        if r.kind == "real":
            check(x.auc.std(), r.auc_seed_sd)
    print(
        "Paired timing, weak shifts, positive controls, fixed local and system readouts OK"
    )


def real(root):
    df = load(root, "metrics")
    assert len(df) == 93 * 9 and len(load(root, "blocks")) == 93
    assert len(load(root, "scores")) == 72 * 9
    for r in load(root, "normal").itertuples():
        # The cutoff itself is the 486th smallest (index 485). Only strict
        # exceedances count. These nine calibration banks have no ties there.
        assert r.n == 510 and abs(r.cal_FPR * r.n - (r.n - 486)) < 1e-10
        check(
            df.loc[df.arm.eq(r.arm) & df.seed.eq(r.seed), "cut"].to_numpy(), r.threshold
        )
    assert len(load(root, "events_seed")) == 738 * 9
    units = df.groupby(FILE + ["arm", "seed"])[M].mean().reset_index()
    check(df.AP, df.own_AP + df.read_AP + df.order_gap + df.cosine_gap)
    history = (
        load(root, "references").groupby(FILE + ["arm", "seed"])[M].mean().reset_index()
    )
    means = (
        pd.concat([units, history])
        .groupby(PANEL + ["arm", "seed"])[M]
        .mean()
        .sort_index()
    )
    stored = load(root, "by_seed").set_index(PANEL + ["arm", "seed"])[M].sort_index()
    assert means.index.equals(stored.index)
    check(means, stored)
    for r in load(root, "ap_intervals").itertuples():
        a, *b = r.statistic.split("-")
        f = means.loc[(r.domain, r.panel, a), "AP"]
        values = f if not b else f - means.loc[(r.domain, r.panel, b[0]), "AP"]
        check(values.mean() if r.seed == "mean" else values.loc[int(r.seed)], r.AP)
    devices = load(root, "devices")
    for panel in ("public", "query"):
        for a, b in PAIRS:
            f = devices[(devices.panel == panel) & devices.comparison.eq(a + "-" + b)]
            assert len(f) == f.file.nunique() == 28
            for s in SEEDS:
                check(
                    f["AP_" + str(s)].mean(),
                    means.loc[("SMD", panel, a, s), "AP"]
                    - means.loc[("SMD", panel, b, s), "AP"],
                )
    events = load(root, "event_summary")
    grouped = (
        events[events.duration.eq("all")].set_index(PANEL + ["comparison"]).sort_index()
    )
    check(
        grouped.macro_AP_change,
        load(root, "paired").set_index(PANEL + ["comparison"]).sort_index().AP,
    )
    assert len(grouped) == 18 and len(load(root, "cases")) == 15
    per_event = load(root, "events")
    check(per_event.delta_rank, per_event.rank_delta_pairs2 / per_event.rank_pairs2)
    signs = per_event.groupby(PANEL + ["comparison"]).rank_delta_pairs2
    for name, direction in (("up", 1), ("down", -1), ("tie", 0)):
        counts = signs.apply(lambda v: np.sum(np.sign(v) == direction))
        check(grouped[name], counts.reindex(grouped.index))
    print(
        "Public and QUERY axes, working points, AP intervals, event sums and all SMD pairs OK"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DOC)
    p.add_argument("--history", action="store_true")
    p.add_argument(
        "--only", choices=("plans", "endpoints", "source", "mechanisms", "real")
    )
    args = p.parse_args()
    for check_fn in (plans, endpoints, source, mechanisms, real):
        if args.only is None or args.only == check_fn.__name__:
            check_fn(args.root)
    if args.history:
        history(args.root)
