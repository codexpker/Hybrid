"""Two streams for Time only. No cross-step caches or new parameters."""

import torch
from torch.nn import functional as F
from ..model import LAGS, N, P, restore_read_range
from ..receiver_visibility import direct_receiver


def peer_stream(m, x):
    r = m.read
    assert m.cell == "C" and r.arm == "alpha0" and r.peers_only and not m.training
    b, _, c = x.shape
    raw = x.mT
    h = m.encoder(
        raw.unflatten(-1, (N, P)), output_hidden_states=False
    ).last_hidden_state
    valid = torch.ones_like(raw, dtype=torch.bool)
    y = raw - r.history(raw, valid)
    # Retain the exact floating-point zero-order transform, including the basis.
    phase = raw.new_zeros((b, N, P))
    re = torch.einsum("if,bnf,jf->bnij", r.basis, phase.cos(), r.basis)
    seg = y[:, :, r.index] * r.inside[None, None, :, :, None]
    zr = torch.einsum("bcnlt,bnft->bcnlf", seg, re).unflatten(-1, (4, 4))
    coef = torch.cat((zr, torch.zeros_like(zr)), -1).permute(0, 2, 4, 1, 3, 5)
    h = h.transpose(1, 2)[:, :, None, :, None, :].expand(-1, -1, 4, -1, len(LAGS), -1)
    vis = r.inside[None, :, None, None, :, None].expand(b, N, 4, c, -1, P)
    lag = (
        (r.index[-1, 0, 0] - r.index[-1, :, 0])
        .float()
        .div(32)[None, None, None, None, :, None]
        .expand(b, N, 4, c, -1, -1)
    )
    token = torch.cat((coef, vis.to(raw.dtype), lag, h), -1).flatten(3, 4)
    key = r.key(token) + r.band[None, None, :, None, :]
    val = r.value(token)
    j = torch.arange(c, device=x.device)
    legal = (j[:, None] != j.repeat_interleave(len(LAGS))[None, :])[None, None, None]
    legal = legal & r.inside.repeat(1, c)[None, :, None, None]
    return y, key, val, legal


def split_bias(r, a, valid, full):
    # Retain the existing stop on the statistics only, never on peer K/V.
    # The receiver rows are *only* masked. Sender columns have no artificial mask.
    y = a.detach()[..., :160]
    u = valid[..., :160].float()
    index = r.offset[:, :160]
    w = (index >= 0)[None, None].expand(len(y), y.size(1), -1, -1).flatten(1, 2).float()
    x = full.detach()[:, :, index.clamp_min(0)].flatten(1, 2) * w
    n = u @ w.mT
    den = n.clamp_min(1)
    sy = y @ w.mT
    sx = u @ x.mT
    yy = y.square() @ w.mT - sy.square() / den
    xx = u @ x.square().mT - sx.square() / den
    xy = y @ x.mT - sy * sx / den
    ok = (n >= 16) & (xx > 1e-6) & (yy > 1e-6)
    rho = (xy / (xx.clamp_min(1e-6) * yy.clamp_min(1e-6)).sqrt()).clamp(
        -0.99999, 0.99999
    ) * ok
    slope = xy / xx.clamp_min(1e-6) * ok
    strength = rho.abs().atanh() * (n - 3).clamp_min(0).sqrt()
    g = r.guide
    return g[0] * (strength - 4).clamp(0, 12) + ok * (
        g[1] * rho + g[2] * n / 80 + g[3] * slope.tanh() + g[4] * rho.square()
    )


def view(m, x, mask, peer):
    r = m.read
    full, key, val, legal = peer
    clean = x.mT.unflatten(-1, (N, P)).masked_fill(mask[..., None], 0)
    h = m.encoder(clean, output_hidden_states=False).last_hidden_state
    valid = (~mask).repeat_interleave(P, -1)
    y = clean.flatten(-2)
    p = r.history(y, valid)
    a = (y - p) * valid
    bias = split_bias(r, a, valid, full)[:, None, None].masked_fill(~legal, -torch.inf)
    q = r.query(h).transpose(1, 2)[:, :, None] + r.band[None, None, :, None, :]
    v = F.scaled_dot_product_attention(q, key, val, attn_mask=bias, dropout_p=0.0)
    w = r.band_weight(h).softmax(-1).permute(0, 2, 3, 1)
    delta = r.output((w[..., None] * v).permute(0, 3, 1, 2, 4).flatten(-2))
    return p.unflatten(-1, (N, P)) + m.head(restore_read_range(h, delta)), p


def opened(m, x, mask, loss=False, peer=None):
    peer = peer_stream(m, x) if peer is None else peer
    a, p = view(m, x, mask, peer)
    b, q = view(m, x, ~mask, peer)
    out = m.outputs(x, torch.where(mask[..., None], a, b), loss)
    if loss:
        out["loss"] = out["loss"] + 0.5 * (
            (p - x.mT).square().mean() + (q - x.mT).square().mean()
        )
    return out


def direct(m, x, mask):
    out = m.outputs(x, direct_receiver(m, x, mask), True)
    hist = []
    for h in (mask, ~mask):
        valid = (~h).repeat_interleave(P, -1)
        p = m.read.history(x.mT * valid, valid)
        hist.append((p - x.mT).square().mean())
    out["loss"] = out["loss"] + sum(hist) * 0.5
    return out


def check(m, x, mask):
    params = tuple(m.parameters())

    def run(fn):
        out = fn(m, x, mask)
        grads = torch.autograd.grad(out["loss"], params, allow_unused=True)
        return out, grads

    ref, g = run(direct)
    cur, h = run(lambda m, x, mask: opened(m, x, mask, True))
    assert [v is None for v in g] == [v is None for v in h]
    a, b = [torch.cat([v.flatten() for v in gg if v is not None]) for gg in (g, h)]
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    for k in ("loss", "score", "reconstruction"):
        torch.testing.assert_close(ref[k], cur[k], atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        maximum = 0
        for u in (mask, ~mask):
            base = view(m, x, u, peer_stream(m, x))[0]
            for i in range(x.size(-1)):
                xx = x.clone()
                xx[:, :, i] += u[:, i].repeat_interleave(P, -1) * 7
                got = view(m, xx, u, peer_stream(m, xx))[0]
                e = (base[:, i] - got[:, i]).abs().max().item()
                assert e < 1e-6, e
                maximum = max(maximum, e)
    return dict(
        pred=(ref["reconstruction"] - cur["reconstruction"])
        .detach()
        .abs()
        .max()
        .item(),
        loss=abs((ref["loss"] - cur["loss"]).detach().item()),
        grad=(a - b).abs().max().item(),
        relative=((a - b).norm() / a.norm()).item(),
        hidden=maximum,
    )
