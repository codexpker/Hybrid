"""Separate end-to-end channel relabelling and dense event checks after scoring."""

import sys, time
import torch
from .plan import ROOT, SRC, STATES, digest, write
from .reproduce import test_ranges
from .model import Endpoint


@torch.no_grad()
def verify(k):
    start = time.time()
    torch.manual_seed(k)
    x = torch.randn(12, 8, 192, device="cuda")
    x[1, 3, -1] = float("nan")
    mask = torch.rand_like(x) > 0.02
    order = torch.randperm(8, device="cuda")
    checks = {}
    fixed_slots = {}
    for name in STATES:
        e = Endpoint(k, name)
        a = e(x, mask)
        b = e(x[:, order], mask[:, order])
        c = e(x.masked_fill(~mask, torch.nan))
        assert torch.isfinite(a).all() and torch.equal(a, c)
        fixed_slots[name] = float((a - b).abs().max())
        # DN-Read's five fixed views are indexed by channel slot. Carry their masks with the channel.
        own = e.net.m.own
        key = (x.shape[1], x.device)
        original = own.mask(*key)
        try:
            own.masks[key] = original[:, order, :]
            b = e(x[:, order], mask[:, order])
        finally:
            own.masks[key] = original
        checks[name] = float((a - b).abs().max())
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
    print(k, checks)
    write(
        ROOT / f"verification{k}.json",
        dict(
            seed=k,
            seal=digest(ROOT / "sealed.json"),
            code=digest(SRC / "verification.py"),
            channel_order=order.tolist(),
            max_abs=checks,
            fixed_slots=fixed_slots,
            mask_nan_identical=True,
            dense_VUS_draws=test_ranges() if k == 2025 else 0,
            start=start,
            seconds=time.time() - start,
        ),
    )


if __name__ == "__main__":
    verify(int(sys.argv[1]))
