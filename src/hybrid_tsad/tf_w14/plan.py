"""V14 immutable inputs and decision rules. No target label calls."""

from pathlib import Path
from ..tf_frozen_1220.freeze import D as PRE, p, real, files
from .model import FULL, VAR, NAMES, DIAG
import time

ROOT = Path("results/tf_w14")
OUT = ROOT / "release"
SRC = Path(__file__).parent
SEEDS = p.SEEDS
read, write, digest = p.read, p.write, p.digest
MAIN = "2026-27"
COMPARISONS = {
    "D01-Old": [("D01", 1), ("Old", -1)],
    "Tail-Old": [("Tail", 1), ("Old", -1)],
    "D00-Old": [("D00", 1), ("Old", -1)],
    "D01-Tail": [("D01", 1), ("Tail", -1)],
    "D01-D00": [("D01", 1), ("D00", -1)],
    "interaction": [("D01", 1), ("Tail", -1), ("D00", -1), ("Old", 1)],
    "D11-D01": [("D11", 1), ("D01", -1)],
    "D10-D00": [("D10", 1), ("D00", -1)],
    "D01-Old1": [("D01", 1), ("Old1", -1)],
    "D01-D01_end": [("D01", 1), ("D01_end", -1)],
}


def registration():
    assert not (ROOT / "lock.json").exists()
    prev = read(PRE / "sealed.json")
    assert (
        digest(PRE / "sealed.json")
        == "e98b772522ec8cd99178366d24fa4ceb907d8788a8d7653edc45c7e218d61f9c"
    )
    assert files([PRE / name for name in prev["files"]]) == prev["files"]
    assert real.gate() == prev["parent"]
    l = read(PRE / "lock.json")
    identity = read(p.prior.ROOT / "lock.json")["assets"]
    code = files(
        [
            SRC / name
            for name in ["model.py", "score.py", "plan.py", "tests.py", "protocol.md"]
        ]
    )
    write(
        ROOT / "lock.json",
        dict(
            parent="aa05afd86c4d08773623965ea8eada425f395b0f",
            stamp=time.time(),
            code=code,
            prior=digest(PRE / "sealed.json"),
            v13=prev["parent"],
            v11=digest(p.prior.ROOT / "raw.json"),
            v9=digest(p.base.ROOT / "sealed.json"),
            assets={
                k: {n: v[n] for n in ["C", "Z0", "frozen"]} for k, v in identity.items()
            },
            axes=l["axes"],
            records=l["plan"],
            edit=l["seed"],
            inputs=prev["files"]["inputs.npz"],
            banks=read(p.ROOT / "lock.json")["bank"],
            names=NAMES,
            components=VAR,
            full=FULL,
            detail=DIAG,
            effects=COMPARISONS,
            main=[2026, 2027],
            engineering=2025,
            candidate="Z0.D01",
            steps=0,
            interval=[121804, 121800, 91219101, 91219102, 91219103],
            draws=1000,
        ),
    )


if __name__ == "__main__":
    registration()
