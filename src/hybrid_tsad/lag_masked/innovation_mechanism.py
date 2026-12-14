"""Reuse the independent normal/calibration/test streams and archived paired cells."""

import sys
import time
import numpy as np
import torch
from . import guided_synthetic as g
from .innovation_train import Joint, OUT
from .innovation_predict import signals
from .guided_score import score
from .weak_readout import GRID, edit, STRATA
from .data import write, digest
from .interval_relation import batch


def network(cell, seed):
    model = Joint(cell)
    p = OUT / "syn" / cell / str(seed) / "selected.pt"
    model.load_state_dict(
        torch.load(p, map_location="cpu", weights_only=False)["model"]
    )
    return model.cuda().eval(), digest(p)


@torch.no_grad()
def run(cell):
    g.network = network
    g.OUT = OUT
    g.main(cell, 2025)
    start = time.monotonic()
    root = OUT / "mechanism" / (cell + "2025")
    model, sha = network(cell, 2025)
    conf = torch.load(root / "calibration.pt", map_location="cuda", weights_only=False)
    torch.save(dict(**conf, network=sha), root / "bound.pt")
    masks = g.evaluation_masks(8, "cuda")
    for k, (lag, sig) in enumerate(STRATA):
        # Paired subset fixed by background index, two signs per cell.
        x, order = batch(65000000 + 100000 * k, 96, k)

        def infer(x):
            w = torch.as_tensor(x, dtype=torch.float32, device="cuda")
            data, _ = g.extract_fixed(w, model, masks)
            return score(data, conf["params"])[0][:, [0, 1, 5]].cpu().numpy()

        grid = np.stack(
            [
                [
                    infer(edit(x, order[:, [0, 4]], direction * mult * sig, dur))
                    for direction in (1, -1)
                ]
                for mult, dur in GRID
            ]
        )
        clean = infer(x)
        with np.load(root / f"{k}.npz") as z:
            np.testing.assert_allclose(
                grid[GRID.index((0.35, 8))],
                z["confirm"][1:, :96][:, :, [0, 1, 5]],
                rtol=2e-5,
                atol=2e-5,
            )
        np.savez(
            root / f"grid{k}.npz",
            normal=clean,
            scores=grid,
            receiver=order[:, 4],
            threshold=conf["threshold"][:, [0, 1, 5]].cpu().numpy(),
        )
        for sign in (0, 1, -1):
            w = torch.as_tensor(
                edit(x, order[:, [0, 4]], sign * 0.35 * sig, 8), device="cuda"
            )
            vals = signals(w, model, masks, conf["params"], True)
            np.savez(
                root / f"trace{k}_{sign}.npz",
                mask=masks.cpu().numpy(),
                order=order,
                **{q: v.cpu().numpy() for q, v in vals.items()},
            )
        print("grid", k, time.monotonic() - start, flush=True)
    write(
        root / "grid.json", dict(count=96, seconds=time.monotonic() - start, model=sha)
    )


if __name__ == "__main__":
    run(sys.argv[1])
