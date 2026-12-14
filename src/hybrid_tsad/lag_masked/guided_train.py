"""Reuse the two archived schedulers, including the draw order and optimizer."""

import sys
from pathlib import Path

import torch

from . import engine as E
from . import interval_relation as old
from .guided_model import Guided
from .range_restoration import RUN

OUT = Path("results/lag_masked_guided_v1")


class Trial:
    model = staticmethod(Guided)
    verify_warm = staticmethod(RUN.verify_warm)

    @staticmethod
    def endpoint(arm, stage, task=None):
        return OUT / "real" / arm / (stage if task is None else stage + "_" + task)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Guided(ck["model_type"].split("_")[-1])
    m.load_state_dict(ck["model"])
    return m.cuda().eval(), ck


if __name__ == "__main__":
    run, arm, *params = sys.argv[1:]
    if run == "syn":
        frozen = old.source

        def init(root, seed):
            parent = frozen(root, seed)
            m = Guided(arm).cuda().eval()
            d = m.load_state_dict(parent.state_dict(), strict=False)
            assert not d.unexpected_keys and set(d.missing_keys) == {
                "read.guide",
                "read.offset",
            } | ({"read.mix"} if arm == "B2" else set())
            return m

        old.source = init
        old.train(Path("results"), OUT / "syn" / arm, int(params[0]))
    elif run == "source":
        E.train_source(2025, arm, experiment=Trial)
    else:
        assert run in ("S", "U")

        E.load = load
        E.train_target(2025, arm, run, *params, experiment=Trial)
