"""Numerical and access checks. Optional full-data prototype supplied separately."""

import sys
import numpy as np
import torch
from .model import VAR, fit, history, measure, suffix, Parents, attach
from ..tf_five.training import Graph


@torch.no_grad()
def run():
    torch.manual_seed(1414)
    for c in (1, 8, 25, 31, 38):
        b = torch.randn(16, c, 192, device="cuda")
        b[0] = torch.nan
        b[1, :, ::2] = torch.nan
        b[2, :, 159] = torch.nan
        b[3, :, 189] = torch.nan
        b[4, 0, 39:84] = torch.nan
        ref, raw, v = fit(b)
        h = history(ref, raw, v)
        z = b.clone()
        z[..., 160:] = torch.randn_like(z[..., 160:])
        alt = fit(z)
        for left, right in zip(h, history(*alt)):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        for left, right in zip(ref[:4], alt[0][:4]):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        assert not h[-1][1].any()
        m = ref.mask
        t, r, frac, valid = suffix(
            ref.z,
            m,
            ref.z,
            h[0][..., -1],
            h[6] * 0,
            torch.ones_like(h[6]),
            h[-1],
            h[1][..., -1],
        )
        assert not valid[2, :, -1].any() and not valid[3, :, 2:].any()
        torch.testing.assert_close(t, r, atol=1e-5, rtol=1e-5)
        for i in range(32):
            k = m[..., -i - 1 :].sum(-1)
            torch.testing.assert_close(
                t[..., i],
                ref.z[..., -i - 1 :].sum(-1) / k.clamp_min(1).sqrt(),
                atol=1e-5,
                rtol=1e-5,
            )
        a = measure(b)
        assert not a[0].any() and a.isfinite().all() and (c > 1 or not a.any())
        q = torch.randperm(c)
        torch.testing.assert_close(a, measure(b[:, q]), atol=4e-6, rtol=4e-6)
        torch.testing.assert_close(
            a, torch.cat([measure(x) for x in b.split(7)]), atol=3e-6, rtol=3e-6
        )
        graph = Graph(lambda x: (measure(x),), b)
        saved = graph(b)[0]
        graph(z)
        torch.testing.assert_close(saved, a, atol=1e-6, rtol=1e-6)
        print("masks, order, suffix, replay", c)
    net = Parents(2025)
    torch.testing.assert_close(
        net.legacy(b),
        attach(net.forward(b), net.gamma, a)[:, [0, 11]],
        atol=1e-6,
        rtol=1e-6,
    )
    if len(sys.argv) > 1:
        sys.path.insert(0, sys.argv[1])
        from reference import components, estimate, arfit
        from independent import batch

        for rho in (0, 0.5, 0.8):
            for j in range(6):
                x = batch(j, rho, 64)[0].astype("f").astype(float)
                f = estimate(x[:, :160])
                expected = components(x, f, arfit(x[:, :160], f))
                vals = (
                    measure(torch.tensor(x.transpose(0, 2, 1).copy(), device="cuda"))[
                        :, :10
                    ]
                    .cpu()
                    .numpy()
                )
                keys = [m for m in VAR if m != "D10_end"]
                diff = abs(
                    vals[:, [VAR.index(m) for m in keys]]
                    - np.stack([expected[m] for m in keys], 1)
                ).max(0)
                # The direct legacy weak() uses k.float().sqrt() even for double inputs.
                assert diff[0] < 2e-7 and diff[1:].max() < 1e-9, diff
                diff = (diff[0], diff[1:].max())
                print("numpy", rho, j, diff)
    print("ok")


if __name__ == "__main__":
    run()
