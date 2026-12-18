"""Sender-only invariants, tested separately from the original incoming path."""

import torch
from .outgoing import pooled, features


@torch.no_grad()
def check(m):
    torch.manual_seed(2025)
    x = torch.randn(2, 3, 192, device="cuda")
    x[:, 1, 4:] = -0.8 * x[:, 0, :-4] + 0.04 * torch.randn_like(x[:, 1, 4:])
    x[:, 2, 4:] = 0.7 * x[:, 0, :-4] + 0.04 * torch.randn_like(x[:, 2, 4:])

    def ref(z, v=None):
        return m._run(z, z.isfinite() if v is None else v, diagnostic=True)[1]

    r = ref(x)
    assert (r.lag[:, 1:] == 4).all() and (r.sender[:, 1:] == 0).all()
    assert (r.levels[:, 1, 6] < 0).all()

    def keep(a, two=False):
        ok = a.ok.clone()
        ok[:, 0] = False
        if not two:
            ok[:, 2] = False
        return a._replace(ok=ok)

    g, zero, pos, due, k, w = pooled(keep(r), "F")
    assert k[0, 1].tolist() == [0, 4, 8, 16] and due[0, 1].tolist() == [0, 4, 12, 28]
    assert not zero.any() and not pos[:, 0, 0].any() and not g[:, 1:].any()
    torch.testing.assert_close(
        g[:, 0, 2], features(r, 8, True)[:, 1] * w[:, 1, 2, None]
    )
    both = pooled(keep(r, True), "F")
    a = both[-1][:, 1:, 2, None]
    torch.testing.assert_close(
        both[0][:, 0, 2],
        (a * features(r, 8, True)[:, 1:]).sum(1) / a.sum(1).clamp_min(1),
    )
    y = x.clone()
    y[:, 0, -4:] += 7
    assert torch.equal(g, pooled(keep(ref(y)), "F")[0])
    y = x.clone()
    y[:, 1, -4:] += 7
    assert torch.equal(pooled(keep(r), "H")[0], pooled(keep(ref(y)), "H")[0])
    assert not torch.equal(g, pooled(keep(ref(y)), "F")[0])
    v = x.isfinite()
    v[:, 1, -1] = False
    for mode in ("H", "F"):
        masked = pooled(keep(ref(x, v)), mode)[0]
        assert not masked[..., 76:].any() and masked.any()
        assert not pooled(ref(torch.ones_like(x)), mode)[0].any()
        assert not pooled(r._replace(lag=torch.full_like(r.lag, 32)), mode)[0].any()
        ix = [2, 0, 1]
        torch.testing.assert_close(
            pooled(ref(x[:, ix]), mode)[0],
            pooled(r, mode)[0][:, ix],
            atol=2e-5,
            rtol=2e-5,
        )
        torch.testing.assert_close(
            pooled(ref(x[:1]), mode)[0], pooled(r, mode)[0][:1], atol=2e-5, rtol=2e-5
        )
    v[:, 1, -32:] = False
    assert not pooled(keep(ref(x, v)), "F")[0].any()
    flat = keep(r)._replace(w=torch.zeros_like(r.w))
    assert not pooled(flat, "H")[0][..., 76:].any()
    assert pooled(flat, "F")[0][..., 76:].any()
    same = x.clone()
    same[:, 1] = same[:, 0] * 0.8
    zr = keep(ref(same))
    assert (zr.lag[:, 1] == 0).all() and pooled(zr, "F")[1][:, 0].all()
    return dict(
        due=due[0, 1].tolist(),
        used=k[0, 1].tolist(),
        negative_rho=r.levels[0, 1, 6].item(),
    )
