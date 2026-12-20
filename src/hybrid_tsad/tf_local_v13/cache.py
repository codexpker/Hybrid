"""Recover z in the original batch shapes. Only source kinds 0,1 receive paired exposures."""

import math
import os
import sys
import time

import numpy as np
import torch

from ..tf_adaptive import model as old
from ..tf_five.adapt import state_id
from ..tf_five.training import captured, save
from .model import Local, extract, fixed, reduce
from .plan import ROOT, SRC, L, cfg, digest, prior, read, v12, write


def augment(x, i):
    a = x[1::3]
    x = x[::3]
    e = torch.nan_to_num(a[..., -1] - x[..., -1])
    assert torch.isfinite(x[..., -1]).logical_or(e == 0).all()
    meta = []
    k = []
    for j in range(4):
        slot = i // 5 * 4 + j
        rng = np.random.default_rng(
            np.random.SeedSequence([91220013, i % 5, slot // 6])
        )
        k.append(int(rng.permutation(cfg()["period"])[slot % 6]))
        y = e[j][e[j] != 0] * (-1, 1)[(i // 5 + j) % 2]
        assert (
            1 <= len(y) <= 6
            and y.min() >= 0.9999
            and y.max() <= 6.0001
            and (y.max() - y.min()) < 0.0001
        )
        meta.append(
            [i % 5, slot, k[-1], len(y), int((i // 5 + j) % 3), int((i // 5 + j) % 2)]
        )
    p = x + e[..., None]
    r = torch.where(
        (torch.arange(192)[None, :] < (192 - torch.tensor(k)[:, None]))[:, None, :],
        p,
        x,
    )
    assert torch.equal(torch.isfinite(x), torch.isfinite(p)) and torch.equal(
        torch.isfinite(r), torch.isfinite(x)
    )
    for j in range(4):

        def eq(b, c):
            return torch.allclose(b, c, rtol=0, atol=0, equal_nan=True)

        meta[j].extend(
            [
                int(eq(a[j], p[j])),
                int(eq(r[j], x[j])),
                int(torch.allclose(a[j], p[j], rtol=1e-6, atol=2e-6, equal_nan=True)),
            ]
        )
    return torch.stack((x, p, r), 1).flatten(0, 1), meta


@torch.no_grad()
def build(k):
    t = time.time()
    lock = read(ROOT / "lock.json")
    refs = lock["assets"][str(k)]

    def check():
        assert all(digest(prior.ROOT / f) == h for f, h in refs["prior_files"].items())
        assert all(
            digest(SRC / f) == lock["code"][f]
            for f in ("model.py", "train.py", "cache.py")
        )

    check()
    d = ROOT / f"cache/{k}"
    source = prior.ROOT / f"cache/{k}/H0/data.pt"
    data = torch.load(source, map_location="cpu", weights_only=True)
    raw = torch.load(prior.ROOT / "91220001.pt", map_location="cpu", weights_only=True)
    ep = old.Endpoint(k, L)

    def ids():
        return [state_id(a) for a in (ep.net, ep.head, ep.scale)]

    start = ids()
    b = ep.scale.b
    assert b.isfinite() and b > 0 and start[0] == refs["C"]
    cache = {}
    rows = []
    exposure = []
    normal = []

    def forward(x, ref=None):
        a, f, v, p = captured(
            cache, tuple(x.shape), lambda z: extract(ep.net, z), x.cuda()
        )
        if ref is not None:
            for left, right in zip((a, f, v), ref[:3]):
                assert torch.equal(left.cpu(), right)
        assert v.any((1, 2)).all() and torch.isfinite(p).all()
        h = fixed(a, v, ep.scale)
        l = a[:, 0] + old.correction(ep.head, "11", f, v, ep.scale)[0]
        torch.testing.assert_close(a[:, 0], a[:, 7] + a[:, 4], rtol=0, atol=0)
        torch.testing.assert_close(
            h,
            torch.logaddexp(a[:, 7], ep.scale.direct(a)) - math.log(2) + a[:, 4],
            rtol=0,
            atol=0,
        )
        return tuple(t.cpu() for t in (p, f, v, h, l, a[:, 0]))

    for i, (x, key) in enumerate(raw):
        assert data[i][-1] == key
        first = forward(x, data[i])
        second = None
        if i % 5 < 2:
            pr, info = augment(x, i)
            exposure.extend(info)
            second = forward(pr)
            assert all(torch.equal(a[::3], c[::3]) for a, c in zip(first, second))
            normal.append(first[-1][::3])
        rows.append((key, first, second))
        if i % 200 == 0:
            print(i, time.time() - t, flush=True)
    assert len(rows) == 1200 and len(exposure) == 1920 and start == ids()
    y = torch.cat(normal).double().numpy()
    assert float(b) == float(np.float32(np.diff(np.quantile(y, [0.1, 0.9]))[0] / 2))
    base = torch.load(
        v12.ROOT / f"cache/{k}/data.pt", weights_only=True, map_location="cpu"
    )
    assert (
        digest(v12.ROOT / f"cache/{k}/data.pt")
        == read(v12.ROOT / f"cache/{k}/done.json")["sha"]
    )
    for (_, a, _), (p, _, _) in zip(rows, base, strict=True):
        assert torch.equal(torch.stack(a[3:], 1), p)
    net = Local(k)
    assert state_id(net) == refs["initial"]
    p, f, v, *_ = rows[0][1]
    z = net(f, v, b.cpu())
    assert (
        not z.any() and not reduce(p, z, v).any() and not reduce(p, z, v, False).any()
    )
    z = torch.rand_like(z)
    assert not reduce(p, z, v & False).any()
    torch.testing.assert_close(reduce(p * 0, z, v), reduce(p, z, v, False))
    check()
    save(d / "data.pt", rows)
    write(d / "exposure.json", exposure)
    write(
        d / "done.json",
        dict(
            seed=k,
            start=t,
            seconds=time.time() - t,
            sha=digest(d / "data.pt"),
            source=digest(source),
            frozen=start,
            lock=digest(ROOT / "lock.json"),
            exposure=digest(d / "exposure.json"),
            b=float(b),
            normal=len(y),
            code=digest(SRC / "model.py"),
            device=os.getenv("CUDA_VISIBLE_DEVICES"),
        ),
    )


if __name__ == "__main__":
    build(int(sys.argv[1]))
