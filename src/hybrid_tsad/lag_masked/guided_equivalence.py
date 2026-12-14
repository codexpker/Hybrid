"""Exact eager verification of the eight trajectories that used graph replay."""

import sys

import torch

from .data import digest, write
from .guided_train import OUT, E, Trial, load


class Verify(Trial):
    @staticmethod
    def endpoint(arm, stage, task=None):
        original = Trial.endpoint(arm, stage, task)
        return original if stage == "source" else OUT / "verification" / original.name


def compare(name):
    mode, task = ("S", None) if name == "S" else ("U", name)
    E.load = load
    E.train_target(2025, "B2", mode, task, experiment=Verify)
    dst = Verify.endpoint("B2", mode, task)
    prev = Trial.endpoint("B2", mode, task)

    def state(folder):
        return torch.load(folder / "final.pt", map_location="cpu", weights_only=False)

    a, b = state(dst), state(prev)

    def err(part):
        return max(
            float((v.double() - b[part][k].double()).abs().max())
            for k, v in a[part].items()
        )

    def flat(z):
        return torch.cat(
            [t.view(-1) for g in z["optimizer"]["state"].values() for t in g.values()]
        )

    write(
        dst / "equivalence.json",
        dict(
            stage=prev.name,
            expected=digest(prev / "final.pt"),
            control=digest(dst / "final.pt"),
            network=err("model"),
            adam=float((flat(a) - flat(b)).abs().max()),
            plan=a["plan"] == b["plan"],
        ),
    )
    print("difference", name, err("model"), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        compare(name)
