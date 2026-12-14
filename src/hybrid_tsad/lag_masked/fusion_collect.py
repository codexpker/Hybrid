"""Collect small result tables, retain numeric input and weight stores separately."""

import json
import sys

import numpy as np
import pandas as pd

from .data import digest
from .fusion_normal import BASE, OLD, OUT, SK, cpath, tasks


def concat(files):
    return pd.concat([pd.read_csv(f) for f in sorted(files)], ignore_index=True)


def collect(final):
    folder = OUT / "tables"
    folder.mkdir(exist_ok=True)
    files = pd.read_csv(SK / "segments.csv")
    for item in ("metrics", "events", "overlap", "gates"):
        f = list((OUT / "eval").glob("*/" + item + ".csv"))
        if final:
            f += list((OUT / "time_eval").glob("*/" + item + ".csv"))
        a = concat(f)
        if final and item == "metrics":
            assert not a.duplicated(
                ["task", "panel", "permission", "stage", "method"]
            ).any()
            assert a.AP_ROC_check.max() < 1e-10
            assert (
                np.isfinite(
                    a[["ROC_AUC", "AP", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr"]]
                )
                .all()
                .all()
            )
            for (p, stage, perm), g in a.groupby(["panel", "stage", "permission"]):
                assert (
                    g[g.domain == "SMD"].groupby("method").task.nunique().eq(28).all()
                )
                assert (
                    g[g.domain != "SKAB"].groupby("method").task.nunique().eq(30).all()
                )
                assert g[g.domain != "SKAB"].method.nunique() == (
                    34 if stage == "Z" else 15
                )
                if p == "public":
                    assert (
                        g[g.domain == "SKAB"]
                        .groupby("method")
                        .task.nunique()
                        .eq((files.ranked > 0).sum())
                        .all()
                    )
        a.to_csv(
            folder / (item + ".csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    for prefix, paths in [
        ("history", (OUT / "background").glob("*.csv")),
        ("links", (OUT / "background").glob("*.link")),
        ("synthetic", OUT.glob("synthetic*.csv")),
    ]:
        data = concat(paths)
        if final:
            if prefix == "synthetic":
                assert data.seed.nunique() == 3 and len(data) == 3 * 6 * 15 * 15
            if prefix == "links":
                assert len(data) == 32
            if prefix == "history":
                assert data.task.nunique() == sum(
                    "beta" in pd.read_csv(q).columns
                    for q in (OUT / "background").glob("*.link")
                )
        data.to_csv(folder / (prefix + ".csv"), index=False)
    if not final:
        return
    meta = []
    for name in ["OLS", "Time"]:
        for task in tasks():
            path = OUT / name / (task + ".json")
            row = json.loads(path.read_text())
            assert row["sha"] == digest(path.with_suffix(".npz"))
            meta.append(dict(tag=name, **row))
    pd.DataFrame(meta).to_csv(folder / "inference.csv", index=False)
    pd.DataFrame(json.loads((OUT / "time/curve.json").read_text())).to_csv(
        folder / "selection.csv", index=False
    )
    done = json.loads((OUT / "time/done.json").read_text())
    other = json.loads((OLD / "real/B1/source/done.json").read_text())
    assert (
        done["parent"] == other["parent"]
        and done["plan"] == other["plan"]
        and done["steps"] == other["steps"] == 4000
    )
    import torch

    weights = [
        torch.load(f / "initial.pt", map_location="cpu", weights_only=False)["model"]
        for f in [OUT / "time", OLD / "real/B1/source"]
    ]
    assert weights[0].keys() == weights[1].keys() and all(
        torch.equal(w, weights[1][k]) for k, w in weights[0].items()
    )
    (folder / "time.json").write_text(json.dumps(done, indent=2))
    assets = []
    for tag in ["C", "B1", "B2", "OLS", "B1time"]:
        for mode in ["Z", "S", "U"] if tag in ("C", "B2") else ["Z"]:
            for task in tasks() if mode == "U" else [""]:
                if tag == "C":
                    path = (
                        BASE / "models/C/source/selected.pt"
                        if mode == "Z"
                        else cpath(task, mode)
                    )
                elif tag == "B1time":
                    path = OUT / "time/selected.pt"
                elif tag == "OLS":
                    continue
                else:
                    path = (
                        OLD
                        / "real"
                        / tag
                        / (
                            "source/selected.pt"
                            if mode == "Z"
                            else (mode + ("_" + task if task else "")) + "/final.pt"
                        )
                    )
                assets.append(
                    dict(
                        branch=tag,
                        mode=mode,
                        task=task,
                        path=str(path),
                        sha=digest(path),
                    )
                )
    pd.DataFrame(assets).to_csv(folder / "weights.csv", index=False)
    pd.DataFrame(
        [
            dict(asset=str(p.relative_to(OUT)), sha=digest(p))
            for p in sorted(OUT.rglob("*"))
            if p.suffix in [".pt", ".npz"] and "parts" not in p.parts
        ]
    ).to_csv(folder / "assets.csv", index=False)
    for name in ("speed", "verify"):
        if (OUT / (name + ".csv")).exists():
            (folder / (name + ".csv")).write_bytes((OUT / (name + ".csv")).read_bytes())


if __name__ == "__main__":
    collect(sys.argv[1] == "final")
