"""Frozen deployment, authenticated scoring, controls and evaluation."""

import sys
from dataclasses import dataclass
from .design import ARMS, PAIRS, ROOT, SEEDS, SOURCES
from ..time_generic_attribution.design import digest, info
from ..time_visibility import score


@dataclass(frozen=True)
class Entry:
    seed: int
    arm: str
    kind: str = "real"
    rep = "Time"
    new = True  # full seven-column bank schema

    @property
    def previous(self):
        if self.arm == "M-N":
            from ..balanced_interaction.score import Endpoint

            return Endpoint(self.kind, self.seed, "Normal")
        if self.arm == "O-N":
            return score.Case(self.seed, "Candidate", self.kind)
        raise ValueError(self.arm)

    @property
    def objective(self):
        return self.arm

    @property
    def full(self):
        return self.arm.startswith("O-")

    @property
    def endpoint(self):
        if self.arm.endswith("-N"):
            return self.previous.endpoint
        return ROOT / "train" / self.kind / str(self.seed) / self.arm / "final.pt"

    @property
    def work(self):
        if self.arm.endswith("-N"):
            return self.previous.work
        return ROOT / "public" / str(self.seed) / self.arm

    @property
    def tag(self):
        if self.arm.endswith("-N"):
            return self.previous.tag
        return f"{self.kind}_{self.seed}_{self.arm}"

    @property
    def banks(self):
        return self.work / "banks" / self.tag

    @property
    def controlled(self):
        return ROOT / "controls" / self.arm / f"{self.kind}{self.seed}"

    def net(self):
        from ..innovation_train import load

        key = digest(self.endpoint)
        assert key == info(self.endpoint.with_name("done.json"))["checkpoint"]
        m, ck = load(self.endpoint)
        assert (
            m.cell == "C"
            and ck["objective"] == "Generic"
            and ck["condition"] == self.arm
        )
        assert (
            ck["step"] == 2000 and ck["kind"] == self.kind and ck["seed"] == self.seed
        )
        assert self.full == (ck["peer_information"] == "complete")
        return m, key


def posthoc(workers):
    from ..time_visibility.evaluate import queue

    queue(
        workers,
        cache=ROOT / "posthoc",
        tables=ROOT / "release",
        cells=[Entry(s, a) for s in SEEDS for a in ARMS],
        pairs=PAIRS,
        arms=ARMS,
        archived=ARMS[:2],
        n_models=12,
        interaction=True,
    )


if __name__ == "__main__":
    job = sys.argv[1]
    if job == "score":
        score.worker(
            int(sys.argv[2]), [Entry(s, a) for a in ("O-G", "M-G") for s in SEEDS]
        )
    elif job == "controlled":
        from ..time_visibility.freeze import run

        kind, seed = SOURCES[int(sys.argv[2])]
        c = Entry(seed, sys.argv[3], kind)
        assert c.arm in ARMS[2:]
        run(kind, seed, True, entry=c)
    elif job == "infer":
        if len(sys.argv) != 8 or sys.argv[6] not in ARMS[2:]:
            raise SystemExit(
                "infer checkpoint sha256 windows.npy scores.npz M-G|O-G cpu|cuda"
            )
        score.infer(
            *sys.argv[2:6],
            full=sys.argv[6] == "O-G",
            device=sys.argv[7],
            condition=sys.argv[6],
        )
    elif job == "evaluate":
        posthoc(int(sys.argv[2]))
    else:
        raise ValueError(job)
