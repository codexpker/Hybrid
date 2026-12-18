"""Portable, label-free reconstruction from the published tables and indices."""

import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


def validate(folder):
    def data(name):
        return pd.read_csv(folder / (name + ".csv"))

    def meta(name):
        return json.loads((folder / (name + ".json")).read_text())

    def digest(path):
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    cfg = meta("plan")
    for name, sha in cfg["code"].items():
        base = Path(__file__).parent
        if name == "detector.py":
            base = base.parent / "conditional_local_events"
        assert digest(base / name) == sha
    models = meta("identity")["models"]
    assert models["F"]["checkpoint"] == models["F-ref"]["checkpoint"]
    assert all(len(v["scores"]) == 67 for v in models.values())
    for mode in ("H", "F"):
        doc = meta(mode)
        assert doc["sha"] == models[mode]["checkpoint"]
        assert doc["stream"] == cfg["config"]["stream"]
        assert doc["plan"] == digest(folder / "plan.json")
        assert doc["trace"] == digest(folder / (mode + "_trace.csv"))
        assert doc["events"] == cfg["counts"] and doc["disabled_exact"]
        assert all(
            all(p[k] == cfg["reference"][k] for k in ["frozen", "own", "predictions"])
            for p in doc["probes"].values()
        )
    ap = data("public_ap").set_index("domain")
    units = data("units").set_index(["domain", "file"])
    u = data("unit_metrics").pivot(
        index=["domain", "file"], columns="model", values="AP"
    )
    ev = data("events")
    assert len(ev) == 462
    for m in models:
        # Each segment's positive precision contributions reconstruct its AP.
        seg = ev.groupby(["domain", "file", "task"])["ap_" + m].sum()
        file = seg.groupby(level=[0, 1]).mean()
        assert file.index.equals(u.index)
        np.testing.assert_allclose(file, u[m], atol=1e-9)
        np.testing.assert_allclose(file.groupby(level=0).mean(), ap[m], atol=1e-9)
    for a, b in [
        ("F", "TF"),
        ("F", "H"),
        ("H", "TF"),
        ("F", "F-ref"),
        ("F", "P"),
        ("F", "B"),
    ]:
        np.testing.assert_allclose(units[a] - units[b], units[a + "-" + b], atol=1e-9)
        np.testing.assert_allclose(ap[a] - ap[b], ap[a + "-" + b], atol=1e-9)
    gate = cfg["config"]["gate"]
    focus = ap.loc[["SMD", "SKAB"]]
    sw = data("swat").set_index("model")
    d = sw.loc["F"] - sw.loc["TF"]
    other = ev[(ev.domain == "SWAT") & (ev.start != 722828)]
    assert len(other) == 34
    wins = {m: int((units.loc[m, "F-TF"] > 0).sum()) for m in focus.index}
    without = units.loc["SMD", "F-TF"].drop("machine-3-7").mean()
    info = focus[["F-H", "F-F-ref"]]
    timing = (
        data("timing").query("level=='system' and mode=='F'").set_index("direction").auc
    )
    stats = dict(
        focus_mean=focus["F-TF"].mean(),
        wins=wins,
        without37=without,
        swat_without_longest=d.AP_without,
        other_onset=other["on_F-TF"].mean(),
        info_mean=info.mean().to_dict(),
        joint=info.index[(info > 0).all(axis=1)].tolist(),
        timing=timing.to_dict(),
    )
    tests = dict(
        focus_positive=(focus["F-TF"] > 0).all(),
        focus_mean=stats["focus_mean"] >= gate["mean"],
        smd=wins["SMD"] >= gate["smd"],
        skab=wins["SKAB"] >= gate["skab"],
        without37=without > 0,
        psm_swat=min(ap.loc["PSM", "F-TF"], d.AP, d.AP_without) >= -gate["max_loss"],
        swat_ranks=min(d.sustained, stats["other_onset"]) >= -gate["max_rank_loss"],
        info=(info.mean() > 0).all()
        and len(stats["joint"]) >= gate["info_joint_domains"],
        timing=timing.both >= gate["timing"]
        and min(timing.hEL, timing.hLE) >= gate["h"],
    )
    print(
        json.dumps(
            dict(
                stats=stats,
                tests={k: bool(v) for k, v in tests.items()},
                advance=all(tests.values()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
