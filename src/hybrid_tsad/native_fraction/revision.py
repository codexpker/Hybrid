"""Fixed precision / causal mean controls. Raw-score and normal-tail controls share parents."""

import sys
import json
from pathlib import Path
from functools import lru_cache
import torch
from .train import fit, normal_groups, digest
from .model import FractionalDensity
from .evaluate import load

OUT = Path("results/native_fraction_revision_v1")
OPTIONS = {
    "scale": ("adaptive", True, False),
    "mean": ("adaptive", False, True),
    "full": ("adaptive", True, True),
    "time": ("time", True, True),
    "fourier": ("fourier", True, True),
}


@lru_cache(12)
def parent(variant, seed, domain="source", init="fresh"):
    if variant == "old":
        return load("adaptive", seed, domain, init)
    arm, split, align = OPTIONS[variant]
    torch.manual_seed(seed)
    net = (
        FractionalDensity(arm, split_precision=split, aligned_mean=align).cuda().eval()
    )
    if init == "random":
        return net, None
    path = OUT / "models" / domain / f"{variant}_{seed}_{init}" / "selected.pt"
    sha = digest(path)
    assert sha == json.loads(path.with_name("receipt.json").read_text())["sha256"]
    net.load_state_dict(torch.load(path, weights_only=True))
    return net, sha


if __name__ == "__main__":
    domain = sys.argv[1]
    groups = normal_groups(domain)
    for spec in sys.argv[2:]:
        v, seed, init = spec.split(":")
        arm, split, align = OPTIONS[v]
        fit(
            groups,
            arm,
            int(seed),
            domain,
            init,
            root=OUT,
            variant=v,
            options=dict(split_precision=split, aligned_mean=align),
        )
