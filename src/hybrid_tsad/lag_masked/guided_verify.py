"""Check frozen replay on every endpoint and join all prediction identities."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import digest, tasks
from .guided_queue import choose
from .guided_train import OUT
from .weak_readout import SHA


def verify():
    from sklearn.metrics import roc_curve

    from ..native_fraction.measure import labels

    checks = []
    operating = []
    chosen = choose()
    models = pd.read_csv(OUT / "models.csv")
    for arm, seed, stage in (
        [("C", s, "Z") for s in SHA]
        + [(a, 2025, "Z") for a in ["B1", "B2", chosen + "time"]]
        + [(chosen, 2025, m) for m in ["U", "S"]]
    ):
        for task in tasks():
            p = OUT / "banks" / arm / str(seed) / stage / (task + ".json")
            if not p.exists():
                continue
            info = json.loads(p.read_text())
            key = "U_" + task if stage == "U" else "source" if stage == "Z" else "S"
            model = (
                SHA[seed]
                if arm == "C"
                else models.loc[
                    (models.arm == arm) & (models.stage == key), "model"
                ].item()
            )
            assert info["network"] == model
            assert info["bank"] == digest(p.with_suffix(".npz"))
            z = np.load(p.with_suffix(".npz"))["scores"]
            y = labels(task)
            for section, (a, b) in info["panels"].items():
                if section == "public" and stage != "Z":
                    continue
                for j in range(z.shape[1]):
                    for i, key in enumerate(info["columns"]):
                        if j and i < 2:
                            continue
                        fp, tp, _ = roc_curve(
                            y[a:b],
                            z[a - info["start"] : b - info["start"], j, i],
                            drop_intermediate=False,
                        )
                        operating.append(
                            dict(
                                bank=info["bank"],
                                panel=section,
                                read=key,
                                permission=["source", "target"][j],
                                tpr5=np.interp(0.05, fp, tp),
                            )
                        )
            if arm != "C":
                continue
            folder = (
                Path("results/lag_masked_range_restoration_v1/banks")
                if seed == 2025
                else Path("results/lag_masked_range_confirmation_v1/banks") / str(seed)
            )
            base = folder / "C" / task / "Z"
            receipt = json.loads((base / "receipt.json").read_text())
            assert receipt["input"]["numeric"] == info["input"]
            assert receipt["input"]["panels"] == info["panels"]
            original = np.load(base / "scores.npz")
            scores = np.load(p.with_suffix(".npz"))["scores"]
            for panel, (a, b) in info["panels"].items():
                s = scores[a - info["start"] : b - info["start"], 0, 0].astype(float)
                old = original["Z_" + panel].astype(float)
                absolute = np.abs(old - s)
                error = (absolute / (1 + abs(old))).max()
                assert error < 2e-5, (task, seed, error)
                checks.append(
                    dict(
                        seed=seed,
                        task=task,
                        panel=panel,
                        points=len(s),
                        max_abs=absolute.max(),
                        max_scaled=error,
                    )
                )
    pd.DataFrame(operating).to_csv(OUT / "operating.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "frozen_replay.csv", index=False)
    rows = []
    for file in (OUT / "first_pass").rglob("*.audit"):
        d = json.loads(file.read_text())
        r = json.loads(file.with_suffix(".json").read_text())
        rows.append(
            dict(
                arm=r["arm"],
                task=r["task"],
                mode=r["mode"],
                seed=r["seed"],
                seconds=r["seconds"],
                accepted=d["verified"] and r["task"] in ["PSM", "SWAT"],
                **d,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "recovery.csv", index=False)
    print(
        "replayed",
        len(checks),
        "largest relative-to-(1+abs) error",
        max(x["max_scaled"] for x in checks),
    )


if __name__ == "__main__":
    verify()
