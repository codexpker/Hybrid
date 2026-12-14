"""Second-pass check of archived banks using fresh, eager masks across the grid."""

import json
import sys

import numpy as np
import torch

from .guided_real import (
    OUT,
    Target,
    digest,
    evaluation_masks,
    extract_fixed,
    model,
    score,
    setup,
    system,
    write,
)


@torch.no_grad()
def audit(path):
    info = json.loads(path.read_text())
    arm, seed, mode, task = (info[key] for key in ("arm", "seed", "mode", "task"))
    setup(seed)
    m, sha = model(arm, seed, mode, task)
    assert sha == info["network"]
    t = Target(task)
    assert t.identity["numeric"] == info["input"]
    bank = path.with_suffix(".npz")
    assert digest(bank) == info["bank"]
    z = np.load(bank)["scores"]
    params = [path.parent / (task if mode == "U" else "shared") / "source.pt"]
    if mode == "Z":
        params.append(path.parent / task / "normal.pt")
    pars = [
        torch.load(p, weights_only=False, map_location="cuda")["params"] for p in params
    ]
    lo, hi = info["start"], info["end"]
    maximum = 0
    for a in [lo, lo + 48, *range(lo + 96, hi, 48 * 128), hi - 48]:
        x = t.get(np.arange(a, a + 48).clip(max=hi - 1))
        data = extract_fixed(x, m, evaluation_masks(x.shape[-1], "cuda"))[0]
        expected = (
            torch.stack([system(score(data, p)[0]) for p in pars], 1).cpu().numpy()
        )
        actual = z[a - lo : a - lo + 48]
        err = np.max(np.abs(actual - expected[: len(actual)]))
        if not np.allclose(actual, expected[: len(actual)], atol=2e-5, rtol=2e-5):
            return False, a - lo, float(err)
        maximum = max(maximum, float(err))
    return True, hi - lo, maximum


if __name__ == "__main__":
    from shutil import copy2

    paths = sorted((OUT / "first_pass").glob("*/*/*/*.json"))
    for path in paths[int(sys.argv[1]) :: 4]:
        ready, n, d = audit(path)
        new = OUT / "banks" / path.relative_to(OUT / "first_pass")
        status = dict(verified=ready, offset=n, maxabs=d)
        write(path.with_suffix(".audit"), status)
        if ready and not new.exists() and path.stem in ("PSM", "SWAT"):
            copy2(path.with_suffix(".npz"), new.with_suffix(".npz"))
            write(new, json.loads(path.read_text()))
        print(path, ready, n, d, flush=True)
