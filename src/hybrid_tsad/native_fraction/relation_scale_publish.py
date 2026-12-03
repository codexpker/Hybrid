"""Seal the three-seed detector comparison and independent AP/ROC checks."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from .train import write, digest
from .relation_scale import OUT
from .revision_metrics import measure


def main():
    paths = sorted((OUT / "banks").glob("*/*/receipt.json"))
    tic = time.monotonic()
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(measure, paths))
    if len(paths) != 180:
        raise ValueError(f"Expected 180 public receipts, found {len(paths)}")
    costs = []
    rows = []
    for path in paths:
        j = json.loads(path.read_text())
        assert j["parent"] == digest(
            OUT / "models" / f"{j['variant']}_{j['seed']}.json"
        )
        f = pd.read_csv(path.with_name("metrics.csv"))
        assert (f.bank == digest(path.with_name("scores.npz"))).all()
        rows.append(f)
        costs.append(
            dict(
                task=j["task"],
                arm=j["variant"],
                seed=j["seed"],
                scale=j["parent"],
                input=j["input"]["numeric"],
                bank=j["bank"],
                seconds=j["seconds"],
            )
        )
    df = pd.concat(rows, ignore_index=True)
    assert len(df) == 360 and set(df.panel) == {"public"}
    assert not df.duplicated(["task", "variant", "seed", "name"]).any()
    assert (df.groupby(["variant", "seed", "name"]).task.nunique() == 30).all()
    df.to_csv(OUT / "entity.csv", index=False)
    pd.DataFrame(costs).to_csv(OUT / "banks.csv", index=False)
    models = [
        json.loads(p.read_text()) for p in sorted((OUT / "models").glob("*.json"))
    ]
    write(OUT / "fits.json", models)
    write(
        OUT / "cost.json",
        dict(
            scale_fit_and_calibration_seconds=sum(m["seconds"] for m in models),
            summed_bank_seconds=sum(c["seconds"] for c in costs),
            publication_pass_seconds=time.monotonic() - tic,
            max_ap_roc_difference=df.check.max(),
        ),
    )


if __name__ == "__main__":
    main()
