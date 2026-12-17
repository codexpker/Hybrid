"""Validate archived identities and summarize seed-paired observations."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .train import ROOT, digest

COLS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "US_logit_MAE"]


def build(root, full_only=False):
    dest = root / "summary"
    dest.mkdir(exist_ok=True)

    def save(name, frame):
        frame.to_csv(dest / (name + ".csv"), index=False, float_format="%.10g")

    frames = []
    events = []
    controls = []
    training = []
    cases = [("full", s) for s in (2025, 2026, 2027)]
    if not full_only:
        cases.extend((arm, 2025) for arm in ("time", "global", "joint", "uniform"))
    for arm, seed in cases:
        folder = root / arm / str(seed)
        f = pd.read_csv(folder / "metrics.csv")
        assert f.query("panel=='public'").groupby(
            "domain"
        ).file.nunique().to_dict() == dict(PSM=1, SWAT=1, SMD=28, SKAB=33)
        assert np.isfinite(f[COLS]).all().all()
        if arm == "full":
            assert (
                f.query("panel=='query'")
                .groupby(["stage", "domain"])
                .points.sum()
                .tolist()
                == [64629, 439946] * 3
            )
        frames.append(f.assign(arm=arm))
        events.append(pd.read_csv(folder / "events.csv").assign(arm=arm))
        sig = None
        stream = None
        for stage in ["own", "Z", "S", "PSM", "SMD"] if arm == "full" else ["own", "Z"]:
            meta = json.loads((folder / (stage + ".json")).read_text())
            assert digest(folder / (stage + ".pt")) == meta["sha"]
            if stage == "own":
                sig = meta["signature"]
            if arm != "joint":
                assert sig == meta["signature"]
            if stage == "S":
                stream = meta["stream"]
            if stage in ("PSM", "SMD"):
                assert stream == meta["stream"]
                n, v, u = meta["counts"]
                di = np.asarray(meta["diagnostics"])
                training.append(
                    dict(
                        seed=seed,
                        domain=stage,
                        N=n,
                        V=v,
                        unknown=u,
                        param_L2=meta["delta"],
                        N_grad=di[:, 1].mean(),
                        V_grad=di[:, 2].mean(),
                        samples=len(di),
                    )
                )
            if stage != "own":
                controls.append(
                    pd.read_csv(folder / (stage + "_controlled.csv")).assign(
                        seed=seed, arm=arm
                    )
                )
    save("adaptation", pd.DataFrame(training))
    keys = ["arm", "panel", "domain", "stage", "seed"]
    f = pd.concat(frames)
    units = f.groupby(keys + ["file"], as_index=False)[COLS].mean()
    byseed = units.groupby(keys, as_index=False)[COLS].mean()
    save("by_seed", byseed)
    save("main", byseed.groupby(keys[:-1], as_index=False)[COLS].mean())
    q = units.query("panel=='query'").pivot(
        index=["domain", "seed", "file"], columns="stage", values="AP"
    )
    q["U_minus_S"] = q.U - q.S
    q["U_minus_Z"] = q.U - q.Z
    save("paired", q.reset_index())
    save("paired_seed", q.groupby(["domain", "seed"]).mean().reset_index())
    public = units.query("panel=='public' and seed==2025").pivot(
        index=["domain", "file"], columns="arm", values="AP"
    )
    save("ablation_2025", public.groupby(level=0).mean().reset_index())
    e = pd.concat(events)
    e["long"] = e.length >= 192
    save(
        "event_rank",
        e.groupby(keys + ["long"])
        .agg(
            events=("length", "size"),
            mean_rank=("rank", "mean"),
            tail_rank=("tail_rank", "mean"),
        )
        .reset_index(),
    )
    c = pd.concat(controls)
    groups = ["arm", "stage", "kind", "direction", "level", "amp", "span"]
    assert np.isfinite(c.auc).all()
    save(
        "mechanism_seed",
        c.groupby(groups + ["seed"], as_index=False)[["auc", "ap", "gap"]].mean(),
    )
    save("mechanism", c.groupby(groups, as_index=False)[["auc", "ap", "gap"]].mean())
    print((dest / "main.csv").read_text())


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT, "--full" in sys.argv)
