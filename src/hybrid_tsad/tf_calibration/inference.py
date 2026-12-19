"""One B3, four frozen numbers. A None calibration restores Z."""

import sys
import numpy as np
import torch
from ..tf_mixed.inference import Endpoint as Base, components, state
from .core import read, path, apply, sha


class Endpoint:
    def __init__(self, year, device=None):
        self.base = Base(year)
        self.mapping = None
        if device is not None:
            p = path(year)
            assert sha(p / "maps.json") == read(p / "seal.json")["maps"]
            maps = read(p / "maps.json")
            assert maps["network"] == state(self.base.m)
            self.mapping = maps["records"][device]["U-local"]

    @torch.no_grad()
    def __call__(self, x, valid=None):
        if valid is not None:
            x = x.masked_fill(~valid, torch.nan)
        if self.mapping is None:
            return self.base(x).cpu().numpy()
        # Preserve the original 16-window kernel shape even for a single request.
        blocks = []
        for block in x.split(16):
            batch = torch.cat([block, block[:1].expand(16 - len(block), -1, -1)])
            blocks.append(components(self.base, batch)[: len(block)].cpu().numpy())
        a = np.concatenate(blocks)
        return apply(a, self.mapping)


if __name__ == "__main__":
    year, device, src, out = sys.argv[1:]
    model = Endpoint(int(year), None if device == "Z" else device)
    v = np.load(src)
    x = torch.as_tensor(v["x"], device="cuda", dtype=torch.float32)
    h = (
        torch.as_tensor(v["valid"], device="cuda", dtype=torch.bool)
        if "valid" in v
        else x.isfinite()
    )
    assert x.shape == h.shape and x.shape[-1] == 192
    np.save(
        out, np.concatenate([model(a, b) for a, b in zip(x.split(16), h.split(16))])
    )
