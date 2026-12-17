"""Post-freeze same-seed comparisons only."""

import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from ..conditional_local.evaluate import metrics, entries
from ..lag_masked.data import digest, write
from .train import FOLDER, PARENT
from .score import merge


def swat(out):
    from ..lag_masked.fusion_evaluate import labels, events

    a, b = next(p["public"] for task, _, p, _ in entries("Z") if task == "SWAT")
    y = labels("SWAT")[a:b] > 0
    i, j = max(events(y), key=lambda r: r[1] - r[0])
    assert (a + i, a + j) == (722828, 758728)
    stop = min(j + 192, next((u for u, v in events(y) if u >= j), len(y)))
    assert stop > j and not y[j:stop].any()
    ranks = {}
    for key, path in [("legacy", PARENT), ("events", FOLDER)]:
        z = np.load(path / "Z/SWAT.npy")
        assert len(z) == b - a
        ranks[key] = rankdata(z) / len(z)
        m = pd.read_csv(path / "metrics.csv")
        ref = m.query('domain=="SWAT" and panel=="public"').AP.item()
        np.testing.assert_allclose(average_precision_score(y, z), ref, rtol=1e-8)
    phases = dict(
        entire=(i, j),
        onset=(i, i + 32),
        sustained=(i + 32, j),
        prefix=(i + 32, i + 191),
        full=(i + 191, j),
        recovery=(j, stop),
    )
    rows = []
    for phase, (lo, r) in phases.items():
        old, new = [v[lo:r].mean() for v in ranks.values()]
        rows.append(
            dict(
                phase=phase,
                start=lo + a,
                end=r + a,
                length=r - lo,
                legacy=old,
                events=new,
                change=new - old,
                benefit=(old - new if phase == "recovery" else new - old),
            )
        )
    pd.DataFrame(rows).to_csv(out / "swat.csv", index=False)


def report():
    merge()
    metrics(FOLDER)
    out = FOLDER / "release"
    out.mkdir(exist_ok=True)
    swat(out)
    scores = []
    controls = []
    for key, path, bank in [
        ("legacy", PARENT, "Z_controlled.csv"),
        ("events", FOLDER, "mechanisms.csv"),
    ]:
        m = pd.read_csv(path / "metrics.csv").query('panel=="public"')
        assert m.groupby("domain").file.nunique().to_dict() == dict(
            PSM=1, SWAT=1, SMD=28, SKAB=33
        )
        scores.append(m.assign(model=key))
        c = pd.read_csv(path / bank)
        if key == "legacy":
            c = c.query('kind=="timing" or (amp==.35 and span==8)')
        assert len(c) == 216
        controls.append(c.assign(model=key))
    cols = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5"]
    pairs = pd.concat(scores)
    assert pairs.groupby(["domain", "task", "points", "positives"]).size().eq(2).all()
    units = pairs.groupby(["model", "domain", "file"])[cols].mean()
    pub = units.groupby(["model", "domain"]).mean()
    pub.to_csv(out / "public.csv")
    print(pub)
    units.AP.unstack("model").to_csv(out / "units.csv")
    controls = pd.concat(controls)
    controls.groupby(["model", "kind", "level", "direction"])[
        ["auc", "ap", "gap"]
    ].mean().to_csv(out / "controlled.csv")
    controls.groupby(["model", "kind", "level", "direction", "lag", "sigma"])[
        ["auc", "ap", "gap"]
    ].mean().to_csv(out / "strata.csv")
    costs = []
    for name in ["Z", "holdout"] + [f"lane{i}/done" for i in range(4)]:
        r = json.loads((FOLDER / (name + ".json")).read_text())
        costs.append(dict(job=name, seconds=r["seconds"], peak_bytes=r["peak_bytes"]))
    pd.DataFrame(costs).to_csv(out / "cost.csv", index=False)
    for name in ["Z.json", "holdout.csv"]:
        (out / name).write_bytes((FOLDER / name).read_bytes())
    write(
        out / "identity.json",
        dict(
            legacy=digest(PARENT / "Z.pt"),
            scores={p.stem: digest(p) for p in sorted((FOLDER / "Z").glob("*.npy"))},
        ),
    )


if __name__ == "__main__":
    report()
