"""Deterministic checks without target data. Linux, CPU PyTorch and a C++ compiler."""

import ctypes
import tempfile
import subprocess
from pathlib import Path
import torch
import numpy as np
from . import attribution as stage
from .model import Local, reduce
from .panel import cycle, mass
from .train import unit


def run():
    unit()
    torch.manual_seed(2025)
    p = torch.randn(12, 8, 4)
    f = torch.randn(12, 8, 4, 32)
    d = torch.randn_like(p) * 0.3
    v = torch.rand_like(p) > 0.3
    v[0] = False
    net = Local(2025)
    assert not net(f, v, 1.0).any()
    with torch.no_grad():
        net.layers[-1].weight.normal_()
    g = net(f, v, 1.0)
    assert g.abs().max() <= 1
    ok = (f[..., 11] > 0) & v
    assert not g[~ok].any()
    f[..., :6] = float("nan")
    assert torch.equal(g, net(f, v, 1.0))
    for aligned in [True, False]:
        y = reduce(p, g, v, aligned)
        assert not y[0] and y.abs().max() <= 1.000001
        torch.testing.assert_close(y, reduce(p.flip(1), g.flip(1), v.flip(1), aligned))
        torch.testing.assert_close(
            y,
            reduce(
                p.repeat_interleave(2, 1),
                g.repeat_interleave(2, 1),
                v.repeat_interleave(2, 1),
                aligned,
            ),
        )
    torch.testing.assert_close(reduce(p * 0, d, v), reduce(p, d, v, False))
    pri = torch.stack([torch.randperm(8) for _ in range(4)], 1)
    u = cycle(d, ok, pri)
    assert (u[~ok] == d[~ok]).all() and torch.equal(u.sort(1).values, d.sort(1).values)
    take = ok & (ok.sum(1, keepdim=True) >= 2)
    assert (u[take] != d[take]).all() and torch.equal(u[~take], d[~take])
    for i in range(8):
        y = d.clone()
        y[:, i] = 0
        diff = reduce(p, d, v) - reduce(p, y, v)
        q = mass(p + d, v)
        pred = -torch.log1p((q[:, i] * (-d[:, i]).expm1()).sum(-1))
        torch.testing.assert_close(diff, pred, atol=2e-6, rtol=0)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "stage.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-shared",
                "-fPIC",
                str(stage.SRC / "stage.cpp"),
                "-o",
                str(path),
            ],
            check=True,
        )
        stage.kernel = ctypes.CDLL(str(path)).phase
        stage.kernel.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
        stage.kernel.restype = None
        y = np.zeros(5023, dtype=bool)
        for i, j in [(0, 311), (810, 1026), (1060, 1098), (2782, 2799), (4033, 4894)]:
            y[i:j] = True
        z = np.random.default_rng(13).normal(size=len(y)).round(1)
        s = stage.stages(y)
        h = stage.phase(y, z, s, 0, True)
        for row, w in zip(h[:12], stage.counts(5, 91219101)):
            idx = np.repeat(np.arange(len(y)), w[np.arange(len(y)) // 1024])
            if y[idx].any():
                np.testing.assert_allclose(
                    row,
                    stage.phase(y[idx], z[idx], s[idx], 0, False),
                    atol=1e-10,
                    rtol=0,
                )
    print(
        "PASS masks, support, input exclusion, bounds, cyclic permutation, receiver ablation, Keep, tied stage bootstrap"
    )


if __name__ == "__main__":
    run()
