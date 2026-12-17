"""Recompute statistics from the five matched score records without raw data."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from ..preserved_own_read.tables import public
from ..visibility_generic.tables import read, write, checked
from ..balanced_interaction.tables import paired, summarize, M, RECORD
from .design import ARM, ARMS, PAIRS, CAL, CODE, FLOW, POLICY, PARENTS


def audit(root):
    prev = root.parent / "preserved_own_read"

    def f(k):
        return read(root, k)

    tr = f("training")
    assert len(tr) == tr.seed.nunique() == tr.checkpoint.nunique() == 3
    assert tr.clean_stream.nunique() == 1 and tr.code.nunique() == 1
    dn = read(prev, "training").query("arm==@POLICY").set_index("seed")
    for row in tr.itertuples():
        assert (
            row.condition == ARM
            and row.objective == "clean_aux"
            and row.parameter_policy == POLICY
        )
        assert (
            row.auxiliary_input == "clean"
            and row.peer_information == "complete"
            and row.run_kind == "formal"
        )
        assert (
            row.calibration_code == CODE
            and row.stream == FLOW
            and row.active == 8345
            and row.steps == 2000
        )
        assert (
            row.parent == PARENTS[row.seed]
            and (row.config, row.weight) == CAL[row.seed]
        )
        for key in ["parent", "plan", "weight", "stream", "config"]:
            assert getattr(row, key) == dn.loc[row.seed, key]
    probes = f("preservation")
    assert (
        len(probes) == 36
        and probes.groupby(["seed", "step"]).panel.nunique().eq(3).all()
    )
    assert (
        set(probes.step) == {0, 1, 1000, 2000}
        and (probes.step.eq(0) == probes.delta.eq(0)).all()
    )
    assert (
        probes[["h0", "h1", "h2", "h3", "h4", "own", "own_score", "mean_patch"]]
        .max()
        .max()
        <= 2e-5
    )
    assert set(zip(probes.seed, probes.frozen)) == set(zip(tr.seed, tr.frozen))
    old = read(prev, "preservation").query("arm==@POLICY")
    assert set(zip(old.seed, old.before)) == set(zip(tr.seed, tr.frozen))
    c = f("curves")
    assert len(c) == 126 and c.aux_grad.min() > 0
    a = c.query("step==1 & domain==0").sort_values("seed")
    b = read(prev, "curves").query("arm==@POLICY & step==1").sort_values("seed")
    np.testing.assert_allclose(
        a[["source0", "source1"]], b[["source0", "source1"]], atol=2e-5, rtol=2e-5
    )
    sm = f("smoke")
    assert (
        sm.steps.eq(1).all()
        and sm.run_kind.eq("smoke").all()
        and sm.relative.max() < 1e-4
    )
    assert not set(sm.checkpoint) & set(tr.checkpoint)
    assert (
        set(f("reload").checkpoint) == set(tr.checkpoint)
        and f("reload").cpu_error.max() < 2e-5
    )
    h = f("holdout_blocks")
    assert (
        len(h) == 3 * 2 * 2 * 2 * 3 * 32
        and h.groupby("domain").sha.nunique().eq(1).all()
    )
    assert not h.duplicated(["seed", "domain", "input", "arm", "group", "block"]).any()
    idx = ["domain", "input", "group"]
    hs = write(
        root,
        "holdout_seed",
        h.groupby(idx + ["arm", "seed"], as_index=False).mse.mean(),
    )
    write(root, "holdout", summarize(hs, idx + ["arm"], ["mse"]))
    hd = paired(hs, idx + ["seed"], ["mse"], [(POLICY, ARM)])
    write(root, "holdout_delta", summarize(hd, idx + ["comparison"], ["mse"], True))
    raw = pd.concat(
        [read(prev, "controls").query("task in ['timing','weak']"), f("controls")],
        ignore_index=True,
    )
    assert len(raw) == 15 * 6 * 2 * (3 * 5 + 3)
    keys = ["level", "task", "direction"]
    stats = ["auc", "ap", "normal", "edited", "gap"]
    for key, idx in [
        ("mechanism", keys),
        ("noise", keys + ["noise"]),
        ("strata", keys + ["noise", "lag"]),
    ]:
        seed = write(
            root,
            key + "_seed",
            raw.groupby(idx + ["arm", "seed"], as_index=False)[stats].mean(),
        )
        write(root, key, summarize(seed, idx + ["arm"], stats))
        delta = paired(seed, idx + ["seed"], stats, PAIRS)
        ds = write(
            root,
            key + "_paired",
            summarize(delta, idx + ["comparison"], ["auc", "gap"], True),
        )
        if key == "mechanism":
            merged = f("background_intervals").merge(
                ds.query("level=='system'"),
                on=["task", "direction", "comparison"],
                validate="one_to_one",
            )
            assert len(merged) == 18
            np.testing.assert_allclose(merged.auc_x, merged.auc_y, atol=1e-9)
    print(
        "Input, calibration, smoke, source holdout, controls and paired background draws verified."
    )


def main(root):
    audit(root)
    prev = root.parent / "preserved_own_read"
    m = read(root, "metrics")
    checked(
        read(prev, "metrics"),
        m.query("arm!=@ARM"),
        RECORD + ["seed", "arm", "lo", "hi", "positives"],
        M + ["own_AP", "joint_AP"],
    )
    public(root, arms=ARMS, pairs=PAIRS, archived=ARMS[:-1])
    p = read(root, "paired")
    z = (
        read(root, "ap_intervals")
        .query("seed=='mean'")
        .rename(columns={"statistic": "comparison"})
    )
    idx = ["domain", "panel", "comparison"]
    write(
        root,
        "primary",
        p.merge(z[idx + ["lo", "hi", "fixed_segments"]], on=idx, validate="one_to_one"),
    )
    structural = read(root.parent / "generic_structure", "absolute").query("stage=='G'")
    generics = structural.rename(columns={"mode": "arm"})
    seq = paired(
        generics, ["domain", "seed"], M[:4], [("Time", "Own"), ("FrFT", "Time")]
    )
    seq["comparison"] = seq["comparison"].map(
        {"Time-Own": "Time-G minus Own-G", "FrFT-Time": "FrFT-G minus Time-G"}
    )
    old = read(prev, "effects").query(
        "panel=='public' & comparison in ['G-O0-G-M0','DN-Read-DN-All','DN-Read-G-M0']"
    )
    frame = pd.concat(
        [seq, old, read(root, "effects").query("panel=='public'")], ignore_index=True
    )
    assert len(frame) == 96 and frame.comparison.notna().all()
    write(root, "chain", summarize(frame, ["domain", "comparison"], M[:4], True))
    print("All 1116 historical segment scores checked.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
