"""Offline identity and accounting checks on the released summaries, no model required."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def near(a, b, tol=1.0e-9):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def check(root):
    p = Path(root)

    def record(name):
        return json.loads((p / name).read_text(encoding="utf8"))

    def read(name):
        return pd.read_csv(p / "tables" / (name + ".csv"), float_precision="round_trip")

    signed = record("locked.json")
    registered = record("registered.json")
    assert registered["parent"] == "ead39f0f419e2466fbcd9a3d45e3f4c992fe4d9b"
    assert registered["manifest"] == digest(p / "tables/backgrounds.csv")
    assert signed["input_sha"] == digest(p / "registered.json")
    assert signed["implementation"] == digest(Path(__file__).with_name("score.py"))
    for cfg in signed["thresholds"] + list(record("sealed.json").values()):
        assert cfg["sha256"] == digest(p / cfg["file"])
    origins = read("parent_assets")
    assert len(origins) == 434 and origins.bank.is_unique
    real = read("real_scores")
    syn = read("synthetic_scores")
    assert len(real) == 288 and real.ranking.sum() == 279
    assert not real.duplicated(["task", "panel", "seed"]).any()
    assert real.uniform_error.max() < 1.0e-9
    assert len(syn) == 126 and syn.max_error.max() < 2e-5
    assert not syn.duplicated(["batch", "stratum", "seed"]).any()
    b = read("backgrounds")
    assert len(b) == b.input_sha.nunique() == 42
    assert b[b.batch == "timing3"].start.eq(2066121600).all()
    a = b[b.batch == "weak_new"]
    assert a.start.eq(83000000 + 100000 * a.stratum).all()
    f = read("extraction")
    assert len(f) == 177 and f.name.is_unique and f.old_max_error.max() < 2e-5
    sc = read("scales")
    assert len(sc) == 24
    for seed in (2025, 2026, 2027):
        ref = origins.loc[origins.bank == f"Time-G-{seed}", "sha256"].item()
        for label, suffix in [("Excess", ""), ("Uniform", "_parent")]:
            name = f"config/{seed}{suffix}.json"
            cfg = record(name)
            assert cfg["model"] == ref and cfg["stage"] == "GenericS"
            assert cfg["method"] == label and cfg["weights"] == [0.25] * 4
            if label == "Excess":
                z = real[real.seed == seed]
                assert z.config.eq(digest(p / name)).all() and z.model.eq(ref).all()
            y = sc[(sc.seed == seed) & (sc.method == label)]
            assert y.component.tolist() == ["end", "abs", "sum", "diff"]
            near(y.q, np.maximum(y.q75, 0.01))
            near(y.q, cfg["scale"])
            near(y.k, np.maximum(y.iqr_T, 1e-6) / np.maximum(y.iqr_R, 1e-6))
            near(y.coefficient, y.k / y.q / 4)
            # The frozen fit divides float32 fields. The bank reader promotes to float64.
            near(y.scaled_iqr, y.iqr_R * cfg["k"], 1e-6)
            near(y.threshold, cfg["threshold"])
    d = ["domain", "panel"]
    cols = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr"]
    a = read("complete")
    assert (
        len(a) == 1116 and not a.duplicated(["task", "panel", "seed", "method"]).any()
    )
    assert a.AP_ROC_check.abs().max() < 1e-9
    assert a[cols].ge(0).all().all() and a[cols].le(1).all().all()
    files = a.groupby(d + ["method", "seed", "file"])[cols].mean().reset_index()
    assert files.groupby(d + ["method", "seed"]).size().groupby(
        level=[0, 1]
    ).min().to_dict() == {
        ("PSM", "public"): 1,
        ("PSM", "query"): 1,
        ("SMD", "public"): 28,
        ("SMD", "query"): 28,
        ("SKAB", "public"): 33,
        ("SWAT", "public"): 1,
    }
    base = files.groupby(d + ["method", "seed"])[cols].mean().sort_index()
    near(base, read("full_seed").set_index(d + ["method", "seed"])[cols].sort_index())
    full = read("full").set_index(d + ["method"]).sort_index()
    paired = read("paired_seed").set_index(d + ["comparison", "seed"]).sort_index()
    means = read("paired_full").set_index(d + ["comparison"]).sort_index()
    for n in ("mean", "std", "min", "max"):
        names = [s + "_" + n for s in cols]
        near(full[names], base.groupby(level=[0, 1, 2]).agg(n))
        near(means[names], paired[cols].groupby(level=[0, 1, 2]).agg(n))
    for c in paired.index.get_level_values("comparison").unique():
        left, right = c.split("-")
        near(
            base.xs(left, level="method") - base.xs(right, level="method"),
            paired.xs(c, level="comparison")[cols],
        )
    effect = read("ap_intervals").set_index(d + ["method"])
    near(effect.loc[means.index, "mean"], means.AP_mean)
    assert (effect["lo"].isna() == (effect.segments == effect["sparse"])).all()
    m = d + ["width"]
    a = read("ap_support")
    near(a.delta, a.inside + a.outside)
    for _, frame in a.groupby("width"):
        z = frame.set_index(d + ["comparison"]).sort_index()
        near(z.delta, means.loc[z.index, "AP_mean"])
    keys = m + ["task", "comparison", "seed"]
    ev = (
        read("events")
        .groupby(keys)[["contribution", "inside", "outside"]]
        .sum()
        .sort_index()
    )
    near(
        ev,
        read("ap_parts").set_index(keys)[["delta", "inside", "outside"]].sort_index(),
    )
    plans = read("plans").set_index(["task", "panel"]).sort_index()
    assert len(plans) == 58
    for width, col in ((0.5, "width50"), (0.25, "width25")):
        v = read("support")
        near(
            v[v.width == width].set_index(["task", "panel"]).sort_index().n, plans[col]
        )
    x = read("matched_intervals").pivot(index=m, columns="term", values="mean")
    for coord in ("end", "abs", "sum", "diff"):
        signed_gap = x["signed_gap_" + coord]
        near(signed_gap, x["positive_gap_" + coord] + x["negative_gap_" + coord])
        near(signed_gap + x["anchor_" + coord], x["old_gap_" + coord], 2e-5)
        near(
            x["scales_" + coord] + x["raw_" + coord],
            x["new_term_" + coord] - x["old_term_" + coord],
        )
    for pair in ("Excess-Time", "Excess-Uniform", "Uniform-Time"):
        left, right = pair.split("-")
        near(
            x["repair_" + pair] - x["loss_" + pair],
            x["win_" + left] - x["win_" + right],
        )
    for name in ("distribution", "sign_summary"):
        v = read(name)
        near(v.pos + v.zero + v.neg, 1)
        near(v["mean"], v.negative + v.positive, 1e-7)
        assert v[v.field.isin(["old", "positive", "new"])].neg.eq(0).all()
    keys = ["cohort", "task", "direction", "method"]
    intervals = read("controlled_intervals").set_index(keys).sort_index()
    assert len(intervals) == 72
    syn = read("controlled_paired").groupby(keys).auc
    near(syn.mean(), intervals.auc)
    near(syn.std(), intervals.sd)
    points = read("controlled_summary")
    points = points[points.level == "system"].set_index(keys)
    near(
        intervals.loc[intervals.index.intersection(points.index), "auc"],
        points.loc[intervals.index.intersection(points.index), "auc"],
    )
    assert len(intervals.index.intersection(points.index)) == 36
    if (p / "tables/scale_ledger.csv").is_file():
        from .explain import ledger

        pd.testing.assert_frame_equal(
            read("scale_ledger"), ledger(p).reset_index(drop=True)
        )
    if (p / "tables/zero_sources.csv").is_file():
        for partition, source, extra in [
            ("secant", "zero_sources", []),
            ("secant_devices", "zero_devices", ["task"]),
        ]:
            sec = read(partition)
            data = read(source)
            keys = m + extra
            for item in ("case", "control", "gap"):
                a = sec.pivot(index=keys + ["component"], columns="term", values=item)
                near(a["signed"] + a["reference"], a["old"], 2e-5)
                near(a["new"] + a["discarded"], a["signed"])
                near(a["discarded"], a["other_positive"] + a["both_nonpositive"])
                near(
                    a["both_nonpositive"],
                    a["both_negative"] + a["one_zero_other_negative"],
                )
                near(
                    a.xs("end", level="component")["one_zero_other_negative"],
                    data.groupby(keys)[item].sum(),
                )
        assert read("zero_flags").n.sum() == 50266
    if (p / "README.md").is_file() and (p / "tables/secant.csv").is_file():
        from .report_tables import table_blocks

        article = (p / "README.md").read_text("utf8")
        for key, block in table_blocks(p).items():
            assert article.count(block) == 1, key
    print(
        "Verified source lock, 414 score banks by index, 1116 panel rows, "
        "all paired AP and sign identities, 58 plans and 72 controlled intervals."
    )
