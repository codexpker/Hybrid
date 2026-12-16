"""Immutable inputs, two distinct parent families, one deployment rule."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from hashlib import sha256

ROOT = Path("results/lag_masked_time_generic_attribution_v1")
IR = Path("docs/experiments/lag_masked/range_restoration/innovation_read")
DOC = IR / "time_generic_attribution"
TABLES = ROOT / "release"
GS = Path("results/lag_masked_generic_structure_v1")
REP = Path("results/lag_masked_swap_repeat_v1")
SWAP = Path("results/lag_masked_swap_v1")
OLD = Path("results/lag_masked_innovation_v1")
SEEDS = (2025, 2026, 2027)
REPS = ("Time", "FrFT")
OBJECTIVES = ("Base", "Generic")
START = "99b884a1e331fce3d3748590fad46d5e03fe9531"
CONTRACT = "fef335c5d5bf94438fd69c8655cf63a6174abe76"
MAPPING = {"Time": "C", "FrFT": "D"}
PROTOCOL = dict(
    parent=START,
    protocol=CONTRACT,
    cell=MAPPING,
    optimizer="AdamW",
    lr=1e-4,
    decay=1e-4,
    clip=1,
    steps=2000,
    micro=4,
    batch_real=[8, 8],
    batch_syn=[12],
    source_weights=[0.5, 0.5],
    normal_mask="1000000*seed+10*step + (d+1 if real else 0)",
    syn_flow="87300000+12*step+i",
    ordinary="masked MSE + 0.005 native patch + history MSE",
    mode="eval+autograd",
    auxiliary="Base 0, Generic frozen lambda, rotation step%5",
    inference="5 complementary pairs; endpoint absolute + final patch cosine deviation",
)


def records(path):
    with open(path, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return Path(path).read_text(encoding="utf8")


def info(path):
    return json.loads(read(path))


def put(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    rows = list(rows)
    assert rows
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


@dataclass(frozen=True)
class Cell:
    kind: str
    rep: str
    seed: int
    objective: str

    def __post_init__(self):
        assert self.rep in REPS and self.objective in OBJECTIVES
        assert self.kind in {"real", "syn"} and self.seed in (
            SEEDS if self.kind == "real" else [2025]
        )

    @property
    def name(self):
        return f"{self.kind}_{self.rep}_{self.seed}_{self.objective}"

    @property
    def new(self):
        return self.rep == "Time" and self.objective == "Base"

    @property
    def tag(self):
        return self.objective + "S" if self.kind == "real" else "Syn" + self.objective

    @property
    def work(self):
        if self.new:
            return ROOT / self.kind / str(self.seed)
        if self.rep == "FrFT" and (self.kind == "real" or self.objective == "Base"):
            return SWAP if self.seed == 2025 else REP / str(self.seed)
        return GS / self.kind / self.rep / str(self.seed)

    @property
    def endpoint(self):
        if (
            self.kind == "real"
            and self.seed == 2025
            and self.rep == "FrFT"
            and self.objective == "Base"
        ):
            return OLD / "real/D/S/final.pt"
        return self.work / self.tag / "final.pt"

    def with_objective(self, name):
        return Cell(self.kind, self.rep, self.seed, name)


def cells(kind=None):
    for k in ("real", "syn"):
        if kind and k != kind:
            continue
        for seed in SEEDS if k == "real" else (2025,):
            for rep in REPS:
                for o in OBJECTIVES:
                    yield Cell(k, rep, seed, o)
