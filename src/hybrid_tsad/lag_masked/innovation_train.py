"""Use archived plans, source selection and synthetic generator."""

from pathlib import Path
import sys
import torch
from .guided_train import Trial, E, old
from .innovation_model import Joint

OUT = Path("results/lag_masked_innovation_v1")


class Run(Trial):
    model = staticmethod(Joint)

    @staticmethod
    def endpoint(cell, stage, task=None):
        return OUT / "real" / cell / (stage if task is None else stage + "_" + task)


def load(path, device="cuda"):
    z = torch.load(path, map_location="cpu", weights_only=False)
    m = Joint(z["model_type"].split("_")[-1])
    m.load_state_dict(z["model"])
    return m.to(device).eval(), z


def select(m, *args):
    def native(x, mask):
        out = m(x, mask)
        return dict(out, loss=out["native"])

    return selection(native, *args)


selection = E.source_loss
frozen = old.source


def synth(cell, root, seed):
    net = Joint(cell).cuda().eval()
    z = net.load_state_dict(frozen(root, seed).state_dict(), strict=False)
    assert not z.unexpected_keys and set(z.missing_keys) == {
        "read.ar.weight",
        "read.offset",
        "read.guide",
    }
    return net


if __name__ == "__main__":
    mode, cell = sys.argv[1:]
    if mode == "source":
        E.source_loss = select
        E.train_source(2025, cell, experiment=Run)
    elif mode == "syn":
        old.source = lambda root, seed: synth(cell, root, seed)
        old.train(Path("results"), OUT / "syn" / cell, 2025)
    else:
        assert mode in ("U", "S") and cell == "D"
        E.load = load
        E.train_target(2025, cell, mode, "PSM" if mode == "U" else None, experiment=Run)
