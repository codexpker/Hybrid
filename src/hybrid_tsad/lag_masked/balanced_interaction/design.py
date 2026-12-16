"""Registered data permissions, four parent hashes and 12 continuation identities."""

from dataclasses import dataclass
import os
from pathlib import Path
from ..time_generic_attribution.design import IR, info, digest, SEEDS

ROOT = Path("results/lag_masked_balanced_interaction_v1")
TABLES = ROOT / "release"
ARCHIVE = Path(os.environ.get("ATTR_DOC", IR))
DOC = ARCHIVE / "balanced_interaction"
PLAN = DOC / "plan.json"
REGISTER = "5204dec"
CFG = info(PLAN)
ARMS = tuple(CFG["arms"])
NAMES = ("TEP", "HAI", "Synthetic")
BANK = ROOT / "quartets"
assert ARMS == ("Normal", "Pair", "Interaction") and CFG["normal_steps"] == 2000


@dataclass(frozen=True)
class Cell:
    kind: str
    seed: int
    arm: str

    def __post_init__(self):
        assert self.arm in ARMS
        assert self.kind in ("syn", "real") and self.seed in (
            SEEDS if self.kind == "real" else [2025]
        )

    @property
    def parent(self):
        return next(
            p
            for p in CFG["parents"]
            if p["kind"] == self.kind and int(p["seed"]) == self.seed
        )

    @property
    def sources(self):
        return (0, 1) if self.kind == "real" else (2,)

    @property
    def base(self):
        return ROOT / self.kind / str(self.seed)

    @property
    def work(self):
        return self.base / self.arm

    @property
    def endpoint(self):
        return self.work / "final.pt"

    @property
    def tag(self):
        return f"{self.kind}_{self.seed}_{self.arm}"

    @property
    def meta(self):
        return dict(kind=self.kind, seed=self.seed, arm=self.arm)

    def identity(self):
        z = info(self.work / "done.json")
        assert (
            z["parent"] == self.parent["sha256"]
            and digest(self.endpoint) == z["checkpoint"]
        )
        assert all(z[k] == v for k, v in self.meta.items()) and z["steps"] == 2000
        return z["checkpoint"]


def cells(kind=None):
    for k, ss in [("syn", [2025]), ("real", SEEDS)]:
        if kind is not None and kind != k:
            continue
        for seed in ss:
            for arm in ARMS:
                yield Cell(k, seed, arm)
