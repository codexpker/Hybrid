"""Reassemble all scale interventions from two independent state forwards."""

import time
import numpy as np
import torch
from ..lag_masked.data import write, digest
from ..conditional_local_events.score import entries
from .model import ROOT, read, Model, SCALES
from .scores import ROLLBACK, MAIN


@torch.no_grad()
def run():
    start = time.monotonic()
    seal = read(ROOT / "seal.json")
    assert read(ROOT / "verified.json")["seal"] == digest(ROOT / "seal.json")
    a, c, u, v = read(ROOT / "frozen.json")["coeff"][MAIN]
    net = Model(["AR-MS"])
    tf = Model(["T0"])
    errors = []
    for key, get, panels, _ in entries("Z"):
        lo, hi = panels["public"]
        idx = np.linspace(lo, hi - 1, 8).astype(int)
        if key == "SWAT":
            idx = np.r_[idx, 722828, 722859, 723019, 740000, 758727, 758728]
        x = get(idx).mT.contiguous()
        z = net(x)[0].double()
        old = tf(x)[0].double()
        path = ROOT / "scores" / (key + ".npy")
        assert digest(path) == seal["tasks"][key]["sha"]
        vals = np.load(path)[idx - lo]
        row = []
        for tag, scales in zip(
            [MAIN, *ROLLBACK], [(), (4,), (8,), (16,), (32,), (4, 8, 32)]
        ):
            y = z.clone()
            for n in scales:
                j = SCALES.index(n)
                y[:, :, j] = old[:, :, j]
            q = (
                a * y[..., 0]
                + c
                + u * y[..., 1].abs().asinh()
                + v * y[..., 2].abs().asinh()
            )
            # Average exponentials of channel logits separately for each scale.
            expected = q.exp().mean(1).mean(1).log() + float(net.tf.bias)
            actual = vals[:, seal["columns"].index(tag)]
            row.append(float(abs(actual - expected.cpu().numpy()).max()))
        errors.append(row)
    assert len(errors) == 67
    err = np.max(errors, 0)
    print(err)
    assert err.max() < 0.002
    write(
        ROOT / "recheck.json",
        dict(
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            n=8 * 67 + 6,
            errors=dict(zip([MAIN, *ROLLBACK], err.tolist())),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
