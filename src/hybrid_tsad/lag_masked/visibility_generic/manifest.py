"""Verify endpoint lineage and matching streams. Publish no tensors."""

import json
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from .design import ROOT, ARMS, SOURCES
from .run import Entry
from .training import identity, Cell
from ..time_generic_attribution.design import digest, info
from ..time_visibility.score import infer
from ..time_visibility.freeze import g


def main():
    torch.set_num_threads(1)
    dest = ROOT / "meta"
    dest.mkdir(exist_ok=True)
    records, curves, checks, probes, clocks = [], [], [], [], []
    for kind, seed in SOURCES:
        for arm in ARMS[2:]:
            c = Entry(seed, arm, kind)
            loc = c.endpoint.parent
            doc = info(loc / "done.json")
            raw = info(loc / "fixed.json")
            key = digest(c.endpoint)
            ck = torch.load(c.endpoint, weights_only=True, map_location="cpu")
            parent, first = identity(Cell(kind, seed, "Normal"), c.full)
            assert raw["first"] == first
            assert key == doc["checkpoint"] != parent["reference"]
            assert (
                digest(loc / "fixed.json") == doc["config"]
                and digest(loc / "curve.jsonl") == doc["curve"]
            )
            for k, v in parent.items():
                assert v == doc[k] == ck[k]
            for k in [
                "code",
                "objective",
                "kind",
                "seed",
                "condition",
                "weight",
                "scale",
                "stream",
                "config",
                "peer_information",
            ]:
                assert doc[k] == ck[k]
            assert {int(v["step"]) for v in ck["optimizer"]["state"].values()} == {2000}
            assert ck["step"] == doc["steps"] == 2000
            assert ck["condition"] == arm and ck["kind"] == kind and ck["seed"] == seed
            assert np.median([r["ratio"] for r in raw["probes"]]) == doc["weight"]
            base = dict(kind=kind, seed=seed, arm=arm)
            cols = []
            for line in (loc / "curve.jsonl").read_text().splitlines():
                row = json.loads(line)
                if row["step"] == 1:
                    for k in ["source0", "source1"] if kind == "real" else ["normal"]:
                        np.testing.assert_allclose(
                            row[k], first[k], rtol=1e-5, atol=1e-6
                        )
                edited = row.pop("aux")
                cols.append(
                    dict(
                        **base,
                        **row,
                        proxy_loss=np.mean([v[0] for v in edited]),
                        proxy_gap=np.mean([v[1] for v in edited]),
                    )
                )
            assert len(cols) == 21
            curves.extend(cols)
            for d, z in enumerate(raw["checks"]):
                checks.append(
                    dict(
                        **base,
                        source=["TEP", "HAI"][d] if kind == "real" else "synthetic",
                        **z,
                    )
                )
            for z in raw["probes"]:
                probes.append(
                    dict(**base, **z, scaled=z["unit"] * doc["weight"] / z["normal"])
                )
            with TemporaryDirectory() as tmp, np.load(c.controlled / "0.npz") as branch:
                x, order = g.batch(65000000, 1024, 0)
                np.testing.assert_array_equal(order, branch["weak_order"])
                path = Path(tmp) / "in.npy"
                np.save(path, np.asarray(x)[:3])
                y = Path(tmp) / "out.npz"
                infer(c.endpoint, key, path, y, c.full, "cpu", condition=arm)
                expected = branch[f"weak{int(c.full)}"][0, :3, :, -1].mean(-1)
                with np.load(y) as result:
                    actual = result["official"]
                    np.testing.assert_allclose(expected, actual, atol=2e-5, rtol=2e-5)
                    error = float(abs(actual - expected).max())
            meta = {
                k: v for k, v in doc.items() if k not in ("scale", "pairs", "condition")
            }
            records.append(
                dict(
                    **meta,
                    arm=arm,
                    reference_path=Entry(seed, arm[0] + "-N", kind).endpoint.as_posix(),
                    pairs="|".join(doc["pairs"]),
                    a1=doc["scale"][0],
                    a2=doc["scale"][1] if kind == "real" else None,
                    cpu_check=error,
                    calibration_s=raw["seconds"],
                    median_sample_ratio=np.median([x["relative"] for x in cols]),
                    clip_rate=doc["clipped"] / 2000,
                    normal_windows=32000 if kind == "real" else 24000,
                    extra_windows=2000 * 8 * len(doc["pairs"]),
                )
            )
            clocks.append(pd.read_csv(c.controlled / "checks.csv").assign(arm=arm))
    frame = pd.DataFrame(records)
    assert frame.checkpoint.nunique() == 8 and frame.parent.nunique() == 4
    assert frame.code.nunique() == 1
    for k in ["stream", "plan", "pairs", "parent"]:
        assert frame.groupby(["kind", "seed"])[k].nunique().eq(1).all()
    for fn, v in [
        ("training", frame),
        ("curves", curves),
        ("checks", checks),
        ("probes", probes),
        ("isolation", pd.concat(clocks)),
    ]:
        pd.DataFrame(v).to_csv(dest / (fn + ".csv"), index=False)
    print(
        frame[
            ["kind", "seed", "arm", "weight", "cpu_check", "clip_rate", "seconds"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
