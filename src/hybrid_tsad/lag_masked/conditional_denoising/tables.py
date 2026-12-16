"""Rebuild comparisons and cross-check both historical controls offline."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from ..visibility_generic.tables import read, write, controlled, public, checked, cells
from .design import ARMS, PAIRS, HISTORY, contrasts


def old(root, name):
    d = read(
        root.parent / "visibility_generic", {"controlled": "controls"}.get(name, name)
    )
    return d[d.arm.isin(ARMS[:2])]


def lineage(root):
    t = read(root, "training")
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    z = old(root, "training")
    h = read(root, "checks")
    banks = read(root, "controlled_banks")
    assert (
        len(t) == t.checkpoint.nunique() == 4
        and t.steps.eq(2000).all()
        and t.code.nunique() == 1
    )
    assert len(h) == 14 and h.relative.max() < 1e-4 and h.hidden.max() < 1e-6
    assert h["masked_difference"].min() > 0 and h.target_effect.abs().min() > 0
    assert h[["encoder", "head", "history", "key", "value", "readout"]].min().min() > 0
    assert t.cpu_check.max() < 2e-5 and len(banks) == 72
    for u in plan["parents"]:
        k, s = u["kind"], int(u["seed"])
        a = t[(t.kind == k) & (t.seed == s)].iloc[0]
        g = z[(z.kind == k) & (z.seed == s)].iloc[0]
        assert (
            a.generic == g.checkpoint == u["generic"]
            and a.reference == g.reference == u["opened"]
        )
        assert a.parent == g.parent == u["sha256"] and a.plan == g.plan == u["plan"]
        assert a.stream == g.stream == u["stream"] and a.pairs == g.pairs
        for arm, sha in zip(ARMS, [a.reference, a.generic, a.checkpoint], strict=True):
            w = banks[(banks.kind == k) & (banks.seed == s) & (banks.arm == arm)]
            assert set(w.k) == set(range(6)) and set(w.model) == {sha}
    keys = ["kind", "seed"]
    probes = read(root, "probes").groupby(keys)
    assert probes.size().eq(8).all()
    np.testing.assert_allclose(
        probes.ratio.median(), t.set_index(keys).sort_index().weight, rtol=1e-14
    )
    x = pd.read_csv(root / "quartets.csv.gz", float_precision="round_trip")
    names = ["EE", "LL", "EL", "LE"]
    x[names] = x[names].astype("float32").astype("float64")
    np.testing.assert_allclose((x.EL + x.LE - x.EE - x.LL) / 2, x.D, atol=1e-12)
    key = keys + ["arm", "lag", "noise", "bank", "level"]
    assert len(x) == 41472 and not x.duplicated(key + ["id"]).any()
    np.testing.assert_allclose(
        x.groupby(key).D.mean(),
        read(root, "pulse").set_index(key).sort_index().D_mean,
        atol=1e-12,
    )
    print(len(x), "background rows and four trajectories verified")


def holdout(root):
    x = read(root, "held")
    assert len(x) == 5376
    key = ["kind", "seed", "source", "arm"]
    group = key + ["group"]
    assert x.groupby(group).step.nunique().eq(128).all()
    assert x["mask"].eq(x.step % 5).all()
    assert x.groupby(["kind", "source"]).bank.nunique().eq(1).all()
    assert (
        x.groupby(["kind", "seed", "source", "step", "group"]).n.nunique().eq(1).all()
    )
    cols = ["clean", "noisy", "shift", "amplitude", "clean_amplitude"]
    for k in cols:
        x[k] *= x.n
    z = x.groupby(group, as_index=False)[cols + ["n"]].sum()
    z["share"] = z.noisy / z.groupby(key).noisy.transform("sum")
    z["positions"] = z.n / z.groupby(key).n.transform("sum")
    z[cols] = z[cols].div(z.n, axis=0)
    z["excess"] = z.noisy - z.clean
    z["rms_shift"] = np.sqrt(z["shift"])
    z["rms_output"] = np.sqrt(z.amplitude)
    cols += ["share", "positions", "excess", "rms_shift", "rms_output"]
    write(root, "held_seed", z)
    write(
        root,
        "held_mean",
        z.groupby(["kind", "source", "arm", "group"], as_index=False)[cols].mean(),
    )
    write(
        root,
        "held_effects",
        cells(z, ["kind", "seed", "source", "group"], cols, ARMS, contrasts),
    )


def main(root, opts):
    if "real" not in opts:
        prior = read(root.parent / "visibility_generic", "background_intervals")
        controlled(
            root,
            arms=ARMS,
            lineage_check=lineage,
            prior_rows=old,
            prior_intervals=prior[prior.comparison.isin(ARMS[:2])],
            compare=contrasts,
        )
        holdout(root)
    if "controls" not in opts:
        public(
            root,
            arms=ARMS,
            pairs=PAIRS,
            history=HISTORY,
            prior_rows=old,
            compare=contrasts,
            include_interaction=False,
        )
        v = read(root, "effects")
        a, b, c = [
            v[v.comparison == h + "-" + k]
            .set_index(["panel", "domain", "seed"])
            .sort_index()
            for h, k in PAIRS
        ]
        cols = [
            "AP",
            "ROC_AUC",
            "VUS_PR",
            "VUS_ROC",
            "fpr",
            "tpr",
            "tpr5",
            "read_AP",
            "own_AP",
            "joint_AP",
        ]
        np.testing.assert_allclose(a[cols], b[cols] + c[cols], atol=1e-12)
        hist = read(root.parent / "visibility_generic", "main")
        checked(
            hist[hist.arm.isin(["Generic", "Base", *ARMS[:2]])],
            read(root, "main").query("arm!='O-DN'"),
            ["domain", "panel", "arm"],
            cols[:7],
        )
        print("historical references and three paired contrasts verified")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
