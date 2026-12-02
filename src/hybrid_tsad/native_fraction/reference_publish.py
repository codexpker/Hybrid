"""Export derived results after checking full task/parent coverage."""

import csv
import json
import pandas as pd
from .reference_model import OUT
from .train import ROOT, digest, write


def main():
    receipts = sorted((OUT / "banks").glob("*/*/receipt.json"))
    tasks = {p.name for p in (ROOT / "inputs").iterdir()}
    assert len(tasks) == 30
    rows = []
    banks = []
    models = []
    curves = []
    adapt = []
    for path in receipts:
        cfg = json.loads(path.read_text())
        p = path.parent
        with (p / "metrics.csv").open() as source:
            d = pd.DataFrame(list(csv.DictReader(source)))
        assert set(d.bank) == {cfg["bank"]} and digest(p / "scores.npz") == cfg["bank"]
        if cfg["mode"] == "adapt":
            expected = {"U", "ordinary", "replay"} | (
                {"F", "normal_support"} if cfg["input"]["eligible"] else set()
            )
            assert set(d.name) == expected
            for k, mat in cfg["weights"].items():
                import numpy as np

                adapt.append(
                    dict(
                        task=cfg["task"],
                        seed=cfg["seed"],
                        mode=k,
                        weight_norm=float(np.linalg.norm(mat)),
                        coefficients=json.dumps(mat),
                    )
                )
        rows.append(d)
        banks.append(
            dict(
                task=cfg["task"],
                variant=cfg["variant"],
                seed=cfg["seed"],
                mode=cfg["mode"],
                parent=cfg["parent"],
                sha256=cfg["bank"],
                input=cfg["input"]["numeric"],
                plan=cfg["input"]["plan"],
                seconds=cfg["seconds"],
                source_or_target_fit_system95=cfg["calibration"]["system95"],
            )
        )
    ent = pd.concat(rows, ignore_index=True)
    assert len(receipts) == 660 and set(ent.task) == tasks
    assert not ent.duplicated(["task", "seed", "variant", "name", "panel"]).any()
    counts = ent.groupby(["variant", "seed", "name", "panel"]).task.nunique()
    assert (
        counts[[idx[2] not in ("F", "normal_support") for idx in counts.index]] == 30
    ).all()
    assert (
        counts[[idx[2] in ("F", "normal_support") for idx in counts.index]] == 12
    ).all()
    for path in sorted((OUT / "models").glob("*/*/receipt.json")):
        c = json.loads(path.read_text())
        assert c["sha256"] == digest(path.with_name("selected.pt"))
        models.append(
            {
                k: c[k]
                for k in (
                    "domain",
                    "seed",
                    "variant",
                    "init",
                    "steps",
                    "selected",
                    "seconds",
                    "plan",
                    "parent",
                    "sha256",
                )
            }
        )
        curves.extend(
            dict(
                domain=c["domain"],
                seed=c["seed"],
                variant=c["variant"],
                step=i,
                nll=loss,
                order=o,
            )
            for i, loss, o in c["curve"]
        )
    assert len(models) == 22
    for name, data in [
        ("entity", ent),
        ("banks", banks),
        ("models", models),
        ("curves", curves),
        ("updates", adapt),
    ]:
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False)
    pilot = OUT.parent / "native_normal_reference" / "models"
    write(
        OUT / "cost.json",
        dict(
            models=len(models),
            banks=len(banks),
            metric_rows=len(ent),
            train_seconds=sum(x["seconds"] for x in models),
            bank_seconds=sum(x["seconds"] for x in banks),
            initial_unpublished_training_seconds=sum(
                json.loads(p.read_text())["seconds"]
                for p in pilot.glob("*/*/receipt.json")
            ),
            max_ap_roc_independent_error=max(map(float, ent.check)),
        ),
    )


if __name__ == "__main__":
    main()
