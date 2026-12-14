"""D warm extension with the archived per-seed warm, plans and native SELECT."""

import sys
from pathlib import Path
from .innovation_train import E, select, Run
from .range_confirmation import ConfirmationRun

ROOT = Path("results/lag_masked_swap_repeat_v1")
SEEDS = (2026, 2027)


def source(seed):
    if seed not in SEEDS:
        raise ValueError(seed)

    class Repeat(Run):
        verify_warm = staticmethod(ConfirmationRun(seed).verify_warm)

        @staticmethod
        def endpoint(cell, stage, task=None):
            assert (cell, stage, task) == ("D", "source", None)
            return ROOT / str(seed) / "Z"

    E.source_loss = select
    E.train_source(seed, "D", experiment=Repeat)


if __name__ == "__main__":
    source(int(sys.argv[1]))
