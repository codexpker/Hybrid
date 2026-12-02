"""Validate fixed matrix and export portable receipts and full-precision metrics."""

import json
import numpy as np
import pandas as pd
from .anchored_model import OUT
from .train import digest, write


def main():
    zero_max = 0.0
    metrics = []
    parents = []
    banks = []
    curves = []
    updates = []
    for p in sorted((OUT / "models").glob("*/*/receipt.json")):
        j = json.loads(p.read_text())
        assert digest(p.with_name("selected.pt")) == j["sha256"]
        curves.extend((j["variant"], j["seed"], *r) for r in j.pop("curve"))
        parents.append(j)
    assert len(parents) == 12
    for p in sorted((OUT / "banks").glob("*/*/receipt.json")):
        j = json.loads(p.read_text())
        assert digest(p.with_name("scores.npz")) == j["bank"]
        if j["variant"] != "cross":
            assert j.get("score_arithmetic") == "reference_exact"
        if j["variant"] == "random":
            with (
                np.load(p.with_name("scores.npz")) as pred,
                np.load(p.parent.parent / "crossover" / "scores.npz") as base,
            ):
                for panel in ("public", "query"):
                    zero_max = max(
                        zero_max,
                        float(
                            np.max(
                                abs(pred["Z_" + panel] - base["simple_simple_" + panel])
                            )
                        ),
                    )
        f = pd.read_csv(p.with_name("metrics.csv"))
        assert (f.bank == j["bank"]).all()
        metrics.append(f)
        params = j.get("params", {})
        for k, v in params.items():
            if k == "Z":
                continue
            d = np.array(v) - np.array(params["Z"])
            updates.append(
                (
                    j["task"],
                    j["variant"],
                    j["seed"],
                    k,
                    np.linalg.norm(d[:34]),
                    np.linalg.norm(d[-4:]),
                    np.ptp(d[-4:]),
                )
            )
        banks.append(
            dict(
                task=j["task"],
                variant=j["variant"],
                seed=j["seed"],
                parent=j["parent"],
                bank=j["bank"],
                input=j["input"]["numeric"],
                plan=j["input"]["plan"],
                seconds=j["seconds"] + j.get("final_score_seconds", 0),
                direct_refresh_seconds=j.get("final_score_seconds", 0),
                adapt_stage_seconds=j.get("training_seconds", 0),
            )
        )
    assert zero_max == 0, zero_max
    assert len(banks) == 480  # 30 cross, 4 x 3 x 30 trained and 3 x 30 random
    df = pd.concat(metrics, ignore_index=True)
    assert not df.duplicated(["task", "variant", "name", "seed", "panel"]).any()
    for (v, name, seed, panel), g in df.groupby(["variant", "name", "seed", "panel"]):
        assert len(g) == (12 if name in ("F", "normal_support") else 30)
    assert len(df) == 1608, len(df)
    for k, v in [
        ("entity", df),
        ("banks", pd.DataFrame(banks)),
        ("models", pd.DataFrame(parents)),
        (
            "curves",
            pd.DataFrame(
                curves, columns="variant seed step fixed_mean_loss nll".split()
            ),
        ),
        (
            "updates",
            pd.DataFrame(
                updates,
                columns="task arm seed method decoder_norm lag_norm lag_contrast_range".split(),
            ),
        ),
    ]:
        v.to_csv(OUT / (k + ".csv"), index=False)
    write(
        OUT / "cost.json",
        dict(
            max_public_query_zero_error=zero_max,
            train_job_seconds=sum(j["seconds"] for j in parents),
            bank_job_seconds=sum(j["seconds"] for j in banks),
            adapt_stage_included_seconds=sum(j["adapt_stage_seconds"] for j in banks),
            max_ap_roc_error=df.check.max(),
        ),
    )


if __name__ == "__main__":
    main()
