"""Single-state inference. Inputs are already in the archived fixed coordinates."""

import argparse
from pathlib import Path
import numpy as np
import torch
from .model import Endpoint
from .plan import STATES, SEEDS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("state", choices=STATES)
    p.add_argument("windows", type=Path, help="float32 [N,C,192] .npy")
    p.add_argument("output", type=Path)
    p.add_argument("--valid", type=Path)
    p.add_argument("--off", action="store_true")
    args = p.parse_args()
    x = np.load(args.windows, allow_pickle=False)
    mask = None if not args.valid else np.load(args.valid, allow_pickle=False)
    assert x.dtype == np.float32 and x.ndim == 3 and len(x) and x.shape[2] == 192
    assert mask is None or mask.shape == x.shape and mask.dtype == bool
    e = Endpoint(args.seed, args.state)
    scores = []
    bs = max(1, 2048 // x.shape[1])
    for i in range(0, len(x), bs):
        sel = slice(i, i + bs)
        s = e(
            torch.from_numpy(x[sel]).cuda(),
            None if mask is None else torch.from_numpy(mask[sel]).cuda(),
            args.off,
        )
        scores.append(s.cpu().numpy())
    out = np.concatenate(scores)
    assert np.isfinite(out).all()
    with args.output.open("xb") as f:
        np.save(f, out)


if __name__ == "__main__":
    main()
