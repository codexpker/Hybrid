"""History-validated innovations, positive conditional precision and bounded local evidence."""

import math
from functools import lru_cache
import torch
from .peer_state import SPLITS, features, predictors
from .structure_chain import T, LOG2PI
from torch_frft.dfrft_module import _get_dfrft_evecs, _dfrft_index

ARMS = ("adaptive", "time", "fourier", "parent_edges")
PARS = 20
WIDTHS = (4, 8, 8, 8, 16, 1, 2, 2, 1)


@lru_cache(4)
def spectral(device):
    basis = _get_dfrft_evecs(8, approx_order=2, device="cpu").real.float().to(device)
    return basis, _dfrft_index(8).float().to(device)


@torch.no_grad()
def history_edge(h):
    n, c, _ = h.shape
    y = h[..., 16:40]
    v = h[..., 40:64]
    y = y - y.mean(-1, True)
    v = v - v.mean(-1, True)
    vy = v.square().mean(-1)
    losses = []
    slopes = []
    for lag in (4, 8, 16):
        a = h[..., 16 - lag : 40 - lag]
        a = a - a.mean(-1, True)
        t = h[..., 40 - lag : 64 - lag]
        t = t - t.mean(-1, True)
        slope = ((y @ a.mT) / 24 / (a.square().mean(-1)[:, None] + 1e-5)).clamp(-4, 4)
        mse = (
            vy[..., None]
            - 2 * slope * (v @ t.mT) / 24
            + slope.square() * t.square().mean(-1)[:, None]
        )
        off = torch.eye(c, device=h.device, dtype=torch.bool)
        losses.append(mse.clamp_min(0).masked_fill(off, torch.inf))
        slopes.append(slope)
    loss = torch.stack(losses, -1).flatten(2)
    best, ind = loss.min(-1)
    gain = torch.stack(slopes, -1).flatten(2).gather(2, ind[..., None])[..., 0]
    ratio = (best + 1e-5) / (vy + 1e-5)
    use = (-24 * ratio.log() > math.log(24) + 2 * math.log(max(1, 3 * (c - 1)))) & (
        vy > 1e-5
    )
    lag = h.new_tensor([4, 8, 16], dtype=torch.long)[ind % 3]
    return use, ind // 3, lag, gain, (best * (24 / 22) + 1e-4).sqrt(), ratio


@torch.no_grad()
def pack(net, flat, x, *, details=False, no_edge=False, parent_features=None):
    f, raw = features(net, x, True) if parent_features is None else parent_features
    b, center, oldidx, g, P, ep, D, y = raw
    _, old, off, _ = predictors(f, raw, flat, x.new_zeros(10), "peer")
    z = f.split(SPLITS, -1)
    use, ix, lag, gain, sd, ratio = history_edge(x[:, :64].mT)
    if no_edge:
        use = torch.zeros_like(use)
    tx = (
        x.mT.gather(1, ix[..., None].expand(-1, -1, 72)).gather(
            2, torch.arange(64, 72, device=x.device) - lag[..., None]
        )
        * gain[..., None]
    )
    err = torch.where(use[..., None], y - tx, old)
    oldtx = D[:, :, -1] - g[..., None] * torch.nn.functional.pad(
        off.gather(1, oldidx)[..., None].expand(-1, -1, 4), (4, 0)
    )
    responsive = torch.where(use[..., None], tx, oldtx)
    # Triangular whitening maps physical innovations and physical shift templates together.
    sym = (P + P.mT) / 2
    root = torch.linalg.cholesky(sym.double()).mT.float()
    R = torch.where(
        use[..., None, None], torch.eye(8, device=x.device) / sd[..., None, None], root
    )

    def whiten(v):
        return (R @ v[..., None])[..., 0]

    ones = torch.ones_like(y)
    d0 = whiten(ones)
    d1 = whiten(ones * torch.linspace(-1, 1, T, device=x.device))
    norm = d0.square().mean(-1, True).sqrt().clamp_min(1e-7)
    context = torch.stack(
        (
            torch.ones_like(sd),
            use.float(),
            -ratio.clamp(0.001, 100).log().tanh(),
            (b.mean(-1) + off).asinh().tanh(),
        ),
        -1,
    )
    tau = torch.where(use[..., None], torch.ones_like(z[5]), z[5])
    ld = torch.where(use, -16 * sd.log(), z[6][..., 0] - 8 * z[5][..., 0].log())
    out = torch.cat(
        (
            context,
            whiten(err),
            d0 / norm,
            whiten(responsive),
            torch.cat(
                (
                    d0 / d0.norm(dim=-1, keepdim=True),
                    d1 / d1.norm(dim=-1, keepdim=True),
                ),
                -1,
            ),
            ld[..., None],
            tau,
            z[7],
            sd[..., None],
        ),
        -1,
    )
    return (
        (
            out,
            (
                ix,
                lag,
                gain,
                use,
                err,
                sd,
                R,
                torch.where(use, ix, oldidx),
                torch.where(use, gain, g),
                torch.where(use, lag, 4),
            ),
        )
        if details
        else out
    )


def evaluate(f, w, arm, what="score"):
    ctx, e, level, tx, dirs, ld, tau, prior, _ = f.split(WIDTHS, -1)
    z = [(ctx * p).sum(-1) for p in w.reshape(5, 4)]
    e = e - 0.5 * z[0].tanh()[..., None] * level - 0.25 * z[1].tanh()[..., None] * tx
    alpha = (
        z[2].sigmoid()
        if arm in ("adaptive", "parent_edges")
        else torch.full_like(z[2], float(arm == "fourier"))
    )
    basis, modes = spectral(f.device)
    u = (torch.cos(alpha[..., None] * modes * (-math.pi / 2)) * basis[0]) @ basis.mT
    u = torch.nn.functional.normalize(u, dim=-1)
    h = math.log(4) * z[3].tanh()
    delta = h.expm1()
    scale = tau * (math.log(4) * z[4].tanh()).exp()[..., None]
    if what == "law":
        return e, u, delta, scale, prior[:, 0], 1 + 0.25 * z[1].tanh()
    ue = (u * e).sum(-1)
    q = (e.square().sum(-1) + delta * ue.square()).clamp_min(0)[..., None] * scale
    logpdf = -0.5 * (q - (ld + h[..., None] + 8 * scale.log()) + 8 * LOG2PI)
    lp = prior[:, 0].log_softmax(-1)
    nll = -(lp + logpdf.sum(1)).logsumexp(-1) / (8 * f.size(1))
    if what == "nll":
        return nll
    d = dirs.unflatten(-1, (2, 8))
    ud = (d * u[..., None, :]).sum(-1)
    projected = (d * e[..., None, :]).sum(-1) + delta[..., None] * ud * ue[..., None]
    strength = projected.square() / (1 + delta[..., None] * ud.square())
    logbf = 0.25 * strength[..., None, :] * scale[..., None] - 0.5 * math.log(2)
    post = (logpdf + lp[:, None]).log_softmax(-1)
    logratio = (post[..., None] + logbf).logsumexp(-2).logsumexp(-1) - math.log(2)
    local = logratio.sigmoid()
    if what == "details":
        return nll, local, local.mean(1), alpha, q, post.exp()
    return local.mean(1)
