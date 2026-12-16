"""Read-only endpoint receipts and independent CPU deployment replay."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from ..balanced_interaction.design import Cell, digest, info
from ..time_generic_attribution.design import put
from .score import ROOT, infer
from .freeze import g


def verify():
    torch.set_num_threads(1)
    dest = ROOT / "meta"
    dest.mkdir(exist_ok=True)
    receipts, curves, predictions = [], [], []
    for kind, seed in [("real", s) for s in (2025, 2026, 2027)] + [("syn", 2025)]:
        c = Cell(kind, seed, "Normal")
        loc = ROOT / "train" / kind / str(seed)
        meta = info(loc / "done.json")
        old = info(c.work / "done.json")
        key = digest(loc / "final.pt")
        assert (
            Path(meta["path"]) == loc / "final.pt"
            and key == meta["checkpoint"] != old["checkpoint"]
        )
        assert old["checkpoint"] == c.identity() == meta["reference"]
        assert meta["curve"] == digest(loc / "curve.jsonl")
        assert meta["plan"] == old["plan"] == c.parent["plan"]
        assert meta["parent"] == c.parent["sha256"]
        ck = torch.load(loc / "final.pt", weights_only=True, map_location="cpu")
        for field in (
            "seed",
            "kind",
            "objective",
            "peer_information",
            "code",
            "parent",
            "plan",
            "reference",
        ):
            assert meta[field] == ck[field]
        states = ck["optimizer"]["state"]
        assert {int(v["step"]) for v in states.values()} == {2000}
        assert ck["step"] == meta["steps"] == 2000
        receipts.append(
            {
                **meta,
                "normal_path": str(c.work / "final.pt"),
                "optimizer_states": len(states),
            }
        )
        for line in (loc / "curve.jsonl").read_text().splitlines():
            curves.append(
                dict(
                    kind=kind,
                    seed=seed,
                    **{
                        "normal": None,
                        "source0": None,
                        "source1": None,
                        **json.loads(line),
                    },
                )
            )
        with (
            TemporaryDirectory() as tmp,
            np.load(ROOT / "trained" / f"{kind}{seed}" / "0.npz") as data,
        ):
            x, order = g.batch(65000000, 1024, 0)
            np.testing.assert_array_equal(order, data["weak_order"])
            x = np.asarray(x)[:3]
            path = Path(tmp) / "x.npy"
            np.save(path, x)
            for mode in (0, 1):
                out = Path(tmp) / f"{mode}.npz"
                infer(loc / "final.pt", key, path, out, full=bool(mode))
                expected = data[f"weak{mode}"][0, : len(x), :, -1].mean(-1)
                with np.load(out) as test:
                    y = test["official"]
                    np.testing.assert_allclose(y, expected, atol=2e-5, rtol=2e-5)
                    predictions.append(
                        dict(
                            kind=kind,
                            seed=seed,
                            full=mode,
                            n=len(x),
                            error=float(np.max(abs(y - expected))),
                        )
                    )
    for name, rows in [
        ("training", receipts),
        ("curves", curves),
        ("cpu_replay", predictions),
    ]:
        put(dest / (name + ".csv"), rows)
    print(
        "checked",
        len(receipts),
        len(curves),
        len(predictions),
        max(r["error"] for r in predictions),
    )


if __name__ == "__main__":
    verify()
