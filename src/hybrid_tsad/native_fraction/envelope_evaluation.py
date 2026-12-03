"""Balanced evaluation of one source-supported response and its controls."""

import sys
import numpy as np
import torch
from .response_envelope import OUT, ARMS
from .operating_state import parent, SEEDS
from .operating_adapt import check
from .operating_eval import run
from .anchored_cross import normals
from .train import ROOT, write, batches
from .revision_tail import groups


def verify():
    for seed in SEEDS:
        for init in ("source", "random"):
            model, _ = parent(ARMS[0], seed, init)
            x = next(
                batches(groups("source")["select"], np.random.default_rng(13802), 8)
            )
            with torch.no_grad():
                original = model.parts(x)
                changed = x.clone()
                changed[:, 64:, 1] += 17
                after = model.parts(changed)
                for i in (0, 1, 2, 3, 4, 6, 7, 8):
                    torch.testing.assert_close(
                        after[i][:, 1], original[i][:, 1], rtol=0, atol=0
                    )
                changed = x.clone()
                changed[:, :64, 1] += 2
                other = model.parts(changed)
                torch.testing.assert_close(
                    (other[1] - other[9])[:, 1],
                    (original[1] - original[9])[:, 1],
                    rtol=1.0e-4,
                    atol=1.0e-4,
                )
                mu, b, p, h = original[:4]
                delta = mu - b
                energy = (
                    (delta[..., None, :] @ p @ delta[..., None])[..., 0, 0]
                    * (-h).exp()
                    * model.dispersion
                )
                assert energy.max() <= model.radius_sq * (1 + 1.0e-4) + 1.0e-6
            result = check(seed, init, ARMS[0])
            write(OUT / "checks" / f"{seed}_{init}_0.json", result)


def shard(i, tasks_to_resume=()):
    normal = {
        t.split("-")[0] if t.startswith(("PSM", "SWAT")) else t: x
        for t, x in normals()
        if not t.startswith("source")
    }
    tasks = sorted(
        (ROOT / "inputs").iterdir(),
        key=lambda p: (p.name != "SWAT", p.name != "PSM", p.name),
    )
    for j, (task, seed, arm) in enumerate(
        (t, s, a) for t in tasks for s in SEEDS for a in ARMS
    ):
        if tasks_to_resume and task.name not in tasks_to_resume:
            continue
        # Rotate arm allocation across devices and seeds to distribute update work.
        if (j + tasks.index(task) + SEEDS.index(seed)) % 4 != i:
            continue
        run(task, arm, seed, "source", normal)
        if arm == ARMS[0]:
            run(task, arm, seed, "random", normal)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        verify()
    else:
        shard(int(sys.argv[1]), sys.argv[2:])
