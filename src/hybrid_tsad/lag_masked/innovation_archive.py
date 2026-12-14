"""Verify paired identities and export only publishable research tables."""

import json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from .innovation_train import Run, OUT
from .data import digest, write, Target
from .guided_train import OUT as PREVIOUS
from .weak_readout import SHA


def state(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def read(path):
    return json.loads(path.read_text())


def same(first, second):
    a, b = state(first)["model"], state(second)["model"]
    assert set(a) == set(b)
    assert all(torch.equal(a[i], b[i]) for i in a)


def export():
    dst = OUT / "tables"
    dst.mkdir(exist_ok=True, parents=True)
    records = []
    curves = []
    norms = []
    checks = []
    for cell in "ABCD":
        d = Run.endpoint(cell, "source")
        s = OUT / "syn" / cell / "2025"
        z = read(d / "done.json")
        assert z["plan"] == read(PREVIOUS / "real/B1/source/done.json")["plan"]
        same(Run.endpoint("D", "source") / "initial.pt", d / "initial.pt")
        parent = digest(Path(z["parent"]))
        curve = read(d / "curve.json")
        syn = [json.loads(t) for t in (s / "curve.jsonl").read_text().splitlines()]
        for kind, root, rows, metric, start in [
            ("synthetic", s, syn, "risk", SHA[2025]),
            ("source", d, curve, "select", parent),
        ]:
            assert [j["step"] for j in rows] == list(range(0, 4001, 200))
            chosen = min(rows, key=lambda r: r[metric])["step"]
            assert chosen == state(root / "selected.pt")["step"]
            assert state(root / "final.pt")["step"] == 4000
            records.append(
                dict(
                    cell=cell,
                    stage=kind,
                    step=chosen,
                    seconds=rows[-1]["seconds"],
                    parent=start,
                    plan=z["plan"] if root == d else "interval_relation/2025",
                    sha=digest(root / "selected.pt"),
                    final=digest(root / "final.pt"),
                    parameters=z["parameters"],
                )
            )
            for r in rows:
                data = dict(cell=cell, stage=kind, **r)
                if "conditions" in r:
                    v = data.pop("conditions")
                    data["visible_rmse"] = np.mean([j["visible_rmse"] for j in v])
                    data["gain"] = np.mean([j["gain"] for j in v])
                curves.append(data)
        for stage in ["Z", "S", "U"] if cell == "D" else ["Z"]:
            directory = OUT / "normal" / (cell + stage)
            checks.append(
                dict(cell=cell, stage=stage, **read(directory / "checks.json"))
            )
            norms.append(pd.read_csv(directory / "normal.csv"))
            root = OUT / "banks" / cell / stage
            w = d / "selected.pt"
            if stage != "Z":
                task = "PSM" if stage == "U" else None
                dd = Run.endpoint(cell, stage, task)
                t = read(dd / "done.json")
                assert (
                    t["steps"] == 2000
                    and t["parent"] == digest(w)
                    and not t["target_labels_read"]
                )
                assert t["plan"] == read(PREVIOUS / "real/B2/S/done.json")["plan"]
                same(w, dd / "initial.pt")
                assert not state(dd / "initial.pt")["optimizer"]["state"]
                w = dd / "final.pt"
                assert digest(w) == t["checkpoint"]
                records.append(
                    dict(
                        cell=cell,
                        stage=stage,
                        step=2000,
                        seconds=t["seconds"],
                        parameters=z["parameters"],
                        parent=t["parent"],
                        plan=t["plan"],
                        sha=t["checkpoint"],
                        final=t["checkpoint"],
                        target_plan=Target("PSM").identity["plan"] if task else None,
                    )
                )
                curves.extend(
                    dict(cell=cell, stage=stage, **json.loads(line))
                    for line in (dd / "curve.jsonl").read_text().splitlines()
                )
            sha = digest(w)
            assert state(root / "source.pt")["network"] == checks[-1]["model"] == sha
            for path in root.glob("*.json"):
                assert read(path)["model"] == sha
    pd.DataFrame(records).to_csv(dst / "training.csv", index=False)
    pd.DataFrame(curves).to_csv(dst / "curves.csv", index=False)
    pd.concat(norms).to_csv(dst / "normal.csv", index=False)
    pd.DataFrame(checks).to_csv(dst / "checks.csv", index=False)
    banks = pd.read_csv(dst / "banks.csv")
    assert len(banks) == 270
    cost = []
    for cell in "ABCD":
        z = OUT / "mechanism" / (cell + "2025")
        cost.append(
            dict(
                cell=cell,
                paired=read(z / "done.json")["seconds"],
                grid=read(z / "grid.json")["seconds"],
            )
        )
    pd.DataFrame(cost).to_csv(dst / "controlled_cost.csv", index=False)
    write(
        dst / "identity.json",
        dict(
            seed=2025,
            torch=str(torch.__version__),
            paired=True,
            scored=int((banks.stop - banks.start).sum()),
            max_abs=float(banks.max_discrepancy.max()),
            parent="b6f1934ae035c549ce7512f34de15e0f7d37afa6",
        ),
    )


if __name__ == "__main__":
    export()
