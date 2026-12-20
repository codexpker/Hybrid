import torch, sys, time
import numpy as np
from ..tf_five.adapt import state_id
from ..tf_five.model import new_head
from ..tf_calibration import core
from .model import parent, Scale, extract, Gate, correction, pool
from .plan import ROOT, read, write, digest
from .train import cross, pairs


def unit():
    h = torch.tensor(
        [3.0, -3.0, 0.0, 1.0, 5.0, 6.0, 2.0, -1.0, 2.0], requires_grad=True
    )
    ids = ["x", "x", "y"]
    ix = pairs(0, ids)
    assert len(ix) == 4 and not pairs(2, ids) and not pairs(1, ["x", "x"])
    ref = torch.stack(
        [
            torch.nn.functional.softplus(h[3 * j + u] - h[3 * i + 1])
            for i, j in ix
            for u in (0, 2)
        ]
    ).mean()
    loss = cross(h, 0, ix)
    torch.testing.assert_close(loss, ref)
    assert torch.isfinite(torch.autograd.grad(loss, h)[0]).all()


@torch.no_grad()
def check(k):
    start = time.time()
    torch.manual_seed(k)
    p = ROOT / f"cache/{k}/H0/done.json"
    while not p.exists():
        time.sleep(1)
    stats = read(p)["stats"]
    s = Scale(stats).cuda()
    n = parent(k)
    d = parent(k, "D")
    assert state_id(d.reader) == state_id(n.reader)
    a = torch.randn(12, 8, 192, device="cuda")
    a[1, 3, -1] = float("nan")
    mask = torch.rand_like(a) > 0.02
    saved = {}
    for t, x, m in [
        ("general", a, None),
        ("mask", a, mask),
        ("constant", torch.zeros_like(a), None),
        ("empty", a, mask & False),
        ("single", a[:, :1], None),
    ]:
        z, f, v, c = extract(n, x, m)
        assert torch.isfinite(z).all() and torch.isfinite(c).all()
        assert torch.equal(z[:, 0], n(x, m))
        assert torch.equal(z[:, 0] + d.head(f, v), d(x, m))
        assert torch.equal(c, pool(f, v))
        if t == "empty":
            assert (
                not s.context(c, v).count_nonzero() and not d.head(f, v).count_nonzero()
            )
        if t == "single":
            assert f[..., 6:28].count_nonzero() == 0
        for row in ("Global", "Adaptive"):
            w = Gate(k, row).cuda()(s.context(c, v), v.any((1, 2)))
            assert torch.equal(z[:, 0], s.mix(z, w)) and (w == 1).all()
        for flag in ("00", "10", "01", "11"):
            assert not correction(new_head(k), flag, f, v, s)[0].count_nonzero()
        q = c - pool(f.flip(1), v.flip(1))
        saved[t] = float(q.abs().max())
        torch.testing.assert_close(q, torch.zeros_like(q), atol=1e-4, rtol=1e-5)
        np.testing.assert_allclose(
            s.v8(z).cpu(),
            core.apply(z[:, [0, 2, 3]].cpu().numpy(), stats["v8"]),
            atol=2e-5,
            rtol=2e-5,
        )
    write(
        ROOT / f"pre{k}.json",
        dict(pool=saved, stats=digest(p), seconds=time.time() - start, seed=k),
    )


if __name__ == "__main__":
    unit()
    check(int(sys.argv[1]))
