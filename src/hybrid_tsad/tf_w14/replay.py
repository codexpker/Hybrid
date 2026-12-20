"""Pre-label independent replay on the original API and local diagnostics."""

import numpy as np
import torch
from ..tf_five.score import chunk
from ..tf_local_v13 import real
import time
from .model import measure
from .plan import ROOT, read, write, digest, SEEDS
from ..tf_local_v13.panel import shared, old, fixed
from ..tf_local_v13.banks import weak, timing
from ..tf_adaptive.banks import other
from ..tf_five.numeric import numeric
from pathlib import Path


@torch.no_grad()
def run():
    assert not (ROOT / "seal.json").exists()
    stamp = time.time()
    out = {}

    def local(key, b, ids, swap=False):
        shape = b.shape[:-2]
        x = torch.from_numpy(np.ascontiguousarray(b)).cuda()
        y = x.flip(0).reshape(-1, 8, 192)
        x = x.reshape(-1, 8, 192)
        idx = np.broadcast_to(ids, shape).flatten()

        def values(change):
            v = (
                torch.cat(
                    [
                        measure(u, v if change else None, True)[1]
                        for u, v in zip(x.split(256), y.split(256))
                    ]
                )
                .cpu()
                .numpy()
            )
            return v[np.arange(len(idx)), idx].reshape(*shape, -1)

        out[key] = values(False)
        if swap:
            out["swap_" + key] = out[key]
            out["sync_" + key] = values(True)

    for i in range(6):
        local(f"v13_{i}", *weak("v13", i))
        for tag in ("old", "v13"):
            for j in range(3):
                local(f"t_{tag}_{i}_{j}", *timing(tag, i, j), True)
    local("ctrl", *other()[:2])
    np.savez(ROOT / "local.npz", **out)
    # Reconstruct from legacy completed scores in higher precision. At most one rounding of the replaced term.
    errors = []
    plan = read(ROOT / "lock.json")
    for k in SEEDS:
        c = old.parent(k)
        z = old.parent(k, "Z0")
        scale = old.frozen(k)
        for t, (lo, hi), o, h, f in plan["records"]:
            a = np.load(ROOT / "axis" / (t + ".npz"))
            ends = np.unique(np.linspace(lo, lo + len(a["w"]) - 1, 4, dtype=int))
            get = numeric(t, o, h, f)
            bs = 2048 // get(np.array([lo])).size(1)
            _, l, r = real.axis(k, "public")[t]["parts"][0]
            size = min(r - l, bs)
            x = chunk(get(np.arange(lo, lo + size)), bs)
            ends = np.arange(lo, lo + size)
            v, _, valid, _, score, _, _ = shared(c, z, x)
            ref = torch.stack([score, fixed(v, valid, scale)], 1).double()
            w = measure(x)[:size, :10]
            ref = ref[:size]
            np.testing.assert_allclose(
                w.cpu().numpy(), a["w"][ends - lo, :10], atol=2e-5, rtol=0
            )
            archived = a["scores"][SEEDS.index(k), ends - lo]
            for j, g in enumerate([z.gamma, c.gamma]):
                q = torch.cat([w, w[:, :1] * 0], 1)
                pred = ref[:, j, None] + g.double() * (q - w[:, :1])
                err = np.abs(
                    pred.cpu().numpy() - archived[:, 11 * j : 11 * j + 11]
                ).max()
                assert err < 2e-5, (t, k, j, err)
                errors.append(float(err))
        print("replay", k, max(errors), flush=True)
    write(
        ROOT / "replay.json",
        dict(
            start=stamp,
            seconds=time.time() - stamp,
            lock=digest(ROOT / "lock.json"),
            code=digest(Path(__file__)),
            local=digest(ROOT / "local.npz"),
            comparisons=len(errors),
            max_abs=max(errors),
        ),
    )


if __name__ == "__main__":
    run()
