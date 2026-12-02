"""Gather the predeclared experiment only after its score and metric receipts exist."""

import json
import csv
import pandas as pd
from .receiver_model import OUT
from .train import digest, write, ROOT


def run():
    tasks = {p.name for p in (ROOT / "inputs").iterdir()}
    assert len(tasks) == 30
    banks = []
    metrics = []
    models = []
    curves = []
    for p in sorted((OUT / "models").glob("*/*/receipt.json")):
        j = json.loads(p.read_text())
        assert digest(p.with_name("selected.pt")) == j["sha256"]
        models.append(
            {
                k: j[k]
                for k in (
                    "domain",
                    "variant",
                    "seed",
                    "init",
                    "parent",
                    "selected",
                    "steps",
                    "plan",
                    "seconds",
                    "sha256",
                )
            }
        )
        curves.extend(
            dict(
                domain=j["domain"],
                variant=j["variant"],
                seed=j["seed"],
                init=j["init"],
                step=i,
                nll=v,
            )
            for i, v in j["curve"]
        )
    assert len(models) == 41
    for p in sorted((OUT / "banks").glob("*/*/receipt.json")):
        j = json.loads(p.read_text())
        assert digest(p.with_name("scores.npz")) == j["bank"]
        with p.with_name("metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert all(a["bank"] == j["bank"] for a in rows)
        metrics.extend(rows)
        banks.append(
            dict(
                task=j["task"],
                variant=j["variant"],
                mode=j["mode"],
                seed=j["seed"],
                parent=j["parent"],
                input_hash=j["input"]["numeric"],
                plan=j["input"]["plan"],
                bank=j["bank"],
                seconds=j["seconds"],
                parameters=json.dumps(j["weights"]),
            )
        )
    assert len(banks) == 960
    df = pd.DataFrame(metrics)
    assert (
        set(df.task) == tasks
        and not df.duplicated(["task", "variant", "name", "seed", "panel"]).any()
    )
    for (v, name, seed, panel), g in df.groupby(["variant", "name", "seed", "panel"]):
        assert len(g) == (12 if name in ("F", "fresh_F", "normal_support") else 30)
    for name, data in [
        ("entity", df),
        ("banks", banks),
        ("models", models),
        ("curves", curves),
    ]:
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False)
    write(
        OUT / "cost.json",
        dict(
            models=len(models),
            banks=len(banks),
            rows=len(df),
            train_seconds=sum(m["seconds"] for m in models),
            bank_seconds=sum(b["seconds"] for b in banks),
            max_independent_ap_roc_error=max(map(float, df.check)),
        ),
    )


if __name__ == "__main__":
    run()
