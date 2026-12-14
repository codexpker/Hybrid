"""Index exact model, calibration and sealed bank identities. Never publish weights."""

import json
from pathlib import Path

import pandas as pd
import torch

from .data import digest
from .guided_queue import choose
from .guided_train import OUT
from .interval_relation import SHA


def index():
    entries = []
    verifications = []
    for item in sorted((OUT / "verification").glob("*/equivalence.json")):
        entry = json.loads(item.read_text())
        entry["seconds"] = json.loads(item.with_name("done.json").read_text())[
            "seconds"
        ]
        assert entry["network"] == entry["adam"] == 0 and entry["plan"]
        verifications.append(entry)
    if verifications:
        pd.DataFrame(verifications).to_csv(OUT / "equivalence.csv", index=False)
    checks = []
    original = Path(
        "results/lag_masked_range_restoration_v1/models/C/source/initial.pt"
    )
    joint = torch.load(original, map_location="cpu", weights_only=False)["model"]
    for path in sorted((OUT / "real").glob("*/source/initial.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        assert all(torch.equal(v, obj["model"][k]) for k, v in joint.items())
        assert len(obj["optimizer"]["state"]) == 0
        checks.append(
            dict(
                arm=path.parent.parent.name,
                initial=digest(path),
                base=digest(original),
                plan=obj["plan"],
            )
        )
    pd.DataFrame(checks).to_csv(OUT / "initial.csv", index=False)
    receipts = []
    for f in sorted((OUT / "mechanism").glob("*/done.json")):
        item = json.loads(f.read_text())
        receipts.append(dict(method=f.parent.name, **item))
    pd.DataFrame(receipts).to_csv(OUT / "mechanism_cost.csv", index=False)
    histories = []
    for file in sorted((OUT / "real").glob("*/*/done.json")):
        meta = json.loads(file.read_text())
        mode = meta.get("mode", "source")
        final = file.with_name("selected.pt" if mode == "source" else "final.pt")
        z = torch.load(final, weights_only=False, map_location="cpu")
        assert digest(final) == meta.get("checkpoint", meta.get("selected_sha"))
        if mode == "source":
            for r in json.loads(file.with_name("curve.json").read_text()):
                histories.append(
                    dict(role="real", arm=meta["arm"], seed=meta["seed"], **r)
                )
            assert (
                digest(Path(meta["parent"]))
                == "29c4e4fe0d23419b308f3ac84ba1ff539570b3953efbbe695968f93e5fcbf199"
            )
            assert (
                meta["plan"]
                == "a518abb8fc3fdaaf2c6e9d8ca8171a4398d4eba1dc72df77063070c2532b17ba"
            )
        else:
            assert (
                meta["plan"]
                == "645f5ed8f54ba9d30292839b769bbfcb3f5d91057164735c5b9d083d6ce3baec"
            )
            assert meta["parent"] == digest(
                OUT / "real" / meta["arm"] / "source" / "selected.pt"
            )
        entries.append(
            dict(
                role="real",
                arm=meta["arm"],
                seed=2025,
                stage=file.parent.name,
                step=z["step"],
                seconds=meta["seconds"],
                guide=z["model"]["read.guide"].tolist(),
                mix=float(z["model"].get("read.mix", 0)),
                model=digest(final),
                path=str(final),
            )
        )
    for name in ("B0", "B1", "B2"):
        for seed in SHA:
            folder = (
                Path("tmp/interval_relation16/out")
                if name == "B0"
                else OUT / "syn" / name
            ) / str(seed)
            file = folder / "selected.pt"
            if not file.exists() or not (folder / "final.pt").exists():
                continue
            z = torch.load(file, map_location="cpu", weights_only=False)
            assert z["parent"] == SHA[seed]
            for line in (folder / "curve.jsonl").read_text().splitlines():
                r = json.loads(line)
                for k in r["conditions"]:
                    histories.append(
                        dict(
                            role="synthetic",
                            arm=name,
                            seed=seed,
                            step=r["step"],
                            select=r["risk"],
                            **k,
                        )
                    )
            entries.append(
                dict(
                    role="synthetic",
                    arm=name,
                    seed=seed,
                    step=z["step"],
                    seconds=r["seconds"],
                    stage="continuation",
                    model=digest(file),
                    path=str(file),
                    guide=z["model"].get("read.guide", torch.zeros(5)).tolist(),
                    mix=float(z["model"].get("read.mix", 0)),
                )
            )
    pd.DataFrame(entries).to_csv(OUT / "models.csv", index=False)
    pd.DataFrame(histories).to_csv(OUT / "curves.csv", index=False)
    pd.DataFrame(
        [
            dict(path=str(f), sha=digest(f))
            for f in OUT.rglob("*.pt")
            if "first_pass" not in f.parts
            and f.name in ("normal.pt", "source.pt", "calibration.pt")
        ]
    ).to_csv(OUT / "scales.csv", index=False)
    banks = []
    for f in sorted((OUT / "banks").glob("*/*/*/*.json")):
        row = json.loads(f.read_text())
        assert digest(f.with_suffix(".npz")) == row["bank"]
        banks.append(row)
    pd.DataFrame(banks).to_csv(OUT / "banks.csv", index=False)
    files = list((OUT / "banks").glob("*/*/*/*.csv"))
    if files:
        table = pd.concat([pd.read_csv(f) for f in files])
        table.to_csv(OUT / "real.csv", index=False)
    print("indexed", len(banks), len(files), "chosen", choose())


if __name__ == "__main__":
    index()
