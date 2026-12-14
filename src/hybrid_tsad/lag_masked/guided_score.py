"""Normal-only location and scale of *interval sums*. No channel IDs."""

import math
from functools import lru_cache

import torch

from .guided_model import best, driver, statistics
from .interval_relation_bank import intervention, reference, regression
from .interval_relation_readout import LENGTHS
from .model import LAGS, evaluation_masks

READS = ("official", "abs", "A0", "channel", "A1", "A2")


@lru_cache(None)
def constants(device):
    return (
        torch.tensor(LAGS, device=device),
        torch.tensor(LENGTHS, device=device),
        torch.tensor([i - 1 for i in LENGTHS], device=device),
    )


def context(x, mask):
    # One fixed chronological holdout for the selected pair. Never fit on the suffix.
    b, c, t = x.shape
    offsets = (
        torch.arange(t, device=x.device)[None, :] - constants(x.device)[0][:, None]
    )
    valid = (~torch.cat([mask, ~mask])).expand(b, -1, -1, -1).reshape(-1, c, t)
    y = x[:, None].expand(-1, 10, -1, -1).reshape(-1, c, t) * valid
    score, j, rho, n, beta, intercept = best(statistics(y, valid, offsets, 112, 12))
    sx, ok = driver(y, valid, offsets, j)
    hist = valid[:, :, :160]
    count = hist.sum(-1).clamp_min(1)
    level = y[:, :, :160].sum(-1) / count
    var = ((y[:, :, :160] - level[..., None]).square() * hist).sum(-1) / count
    sd = var.clamp_min(1e-6).sqrt()
    joint = (ok & valid)[:, :, 112:160]
    nv = joint.sum(-1)
    error = (
        y[:, :, 112:160] - sx[:, :, 112:160] * beta[..., None] - intercept[..., None]
    )
    ratio = ((error.square() * joint).sum(-1) / nv.clamp_min(1)).sqrt() / sd
    ratio = torch.where(nv >= 4, ratio.clamp(max=3), torch.ones_like(ratio))
    rel = (score - 4).clamp(0, 8) / 8
    avail = (
        ok[:, :, -32:].float().flip(-1).cumsum(-1)[..., constants(x.device)[2]]
        / constants(x.device)[1]
    )
    common = torch.stack(
        [
            sd.log(),
            level.asinh(),
            rho.abs(),
            n / 48,
            ratio,
            nv / 24,
            rel,
            rel * (1 - ratio),
        ],
        -1,
    )
    a = rel[:, :, None] * avail
    feat = torch.cat(
        [
            common[:, :, None].expand(-1, -1, 6, -1),
            avail[..., None],
            a[..., None],
            (a * ratio[..., None])[..., None],
        ],
        -1,
    )
    left, right = feat.view(b, 10, c, 6, -1).chunk(2, 1)

    # L<=16 uses only final patch view. L=32 can involve its complement.
    def pick(m):
        return torch.where(m[None, :, :, None, None], left, right)

    end = pick(mask[:, :, -1])
    return torch.cat(
        [end[..., :5, :], 0.5 * (end + pick(mask[:, :, -17]))[..., 5:, :]], -2
    )


def extract(x, m, order=None, lag=None, diag=False):
    masks = evaluation_masks(x.shape[-1], x.device)
    return extract_fixed(x, m, masks, order, lag, diag)


def extract_fixed(x, m, masks, order=None, lag=None, diag=False):
    raw = x.mT
    mask = masks.repeat_interleave(16, -1)
    if m == "oracle":
        pred = reference(raw, order, mask, lag)
    elif m == "regression":
        pred = regression(raw, mask)[0]
    else:
        pred, local, _ = intervention(m, x, masks)
    r = raw[:, None, :, -32:] - pred[..., -32:]
    sums = r.flip(-1).cumsum(-1)[..., constants(x.device)[2]]
    absolute = r[..., -1].abs().mean(1)
    return (
        sums,
        context(raw, mask),
        absolute,
        absolute if isinstance(m, str) else local,
    ), pred if diag else None


def fit_reg(x, y):
    # L independent regressions over observations and channels (or views).
    x = x.flatten(0, -3).transpose(0, 1).double()
    y = y.reshape(-1, 6).T.double()
    mu = x.mean(1, keepdim=True)
    std = x.std(1, keepdim=True).clamp_min(1e-4)
    x = ((x - mu) / std).clamp(-5, 5)

    def solve(y):
        mean = y.mean(1)
        coef = torch.linalg.solve(
            (x.mT @ x) / x.shape[1] + 0.02 * torch.eye(x.shape[-1], device=x.device),
            (x.mT @ (y - mean[:, None]).unsqueeze(-1)) / x.shape[1],
        ).squeeze(-1)
        return mean, coef, mean[:, None] + (x @ coef.unsqueeze(-1)).squeeze(-1)

    a, b, center = solve(y)
    r = y - center
    d, e, z = solve(r.abs().clamp_min(1e-5).log())
    st = (z - d[:, None]).clamp(-3, 3).exp()
    scale = (r / st).square().mean(1).sqrt().clamp_min(1e-6)
    return [v.float() for v in (mu[:, 0], std[:, 0], a, b, e, scale)]


def apply(x, params):
    mu, std, a, b, e, s = params
    z = ((x - mu) / std).clamp(-5, 5)
    return a + (z * b).sum(-1), s * (z * e).sum(-1).clamp(-3, 3).exp()


def weighted(y, x, coef):
    _, s = apply(x, coef)
    w = s.clamp_min(1e-6).pow(-2)
    w = w / w.sum(1, keepdim=True)
    return (y * w).sum(1), torch.cat(
        [(x * w[..., None]).sum(1), w.square().sum(1)[..., None]], -1
    )


def fit(data):
    y, x = data[:2]
    v = y.mean(1)
    n = len(y) // 2
    weight = fit_reg(x[:n], y[:n])
    yw, xw = weighted(y[n:], x[n:], weight)
    eq = x[n:].mean(1)
    return dict(
        shared=(v.mean((0, 1)), v.flatten(0, 1).std(0).clamp_min(1e-6)),
        view=weight,
        channel=fit_reg(eq[..., :2], v[n:]),
        A1=fit_reg(eq, v[n:]),
        A2=fit_reg(xw, yw),
    )


def score(data, params, diagnose=False):
    y, x, ab, off = data
    v = y.mean(1)
    eq = x.mean(1)
    yw, xw = weighted(y, x, params["view"])
    result = [off, ab]
    audit = []
    for name, a, b in [
        ("shared", v, None),
        ("channel", v, eq[..., :2]),
        ("A1", v, eq),
        ("A2", yw, xw),
    ]:
        center, s = params[name] if b is None else apply(b, params[name])
        z = (a - center) / s
        result.append(z.abs().amax(-1))
        if diagnose:
            audit.append(torch.stack([s.expand_as(a), z], -1))
    return torch.stack(result, 1), torch.stack(audit, 1) if diagnose else None


def system(local):
    return torch.cat([local[:, :2].mean(-1), local[:, 2:].amax(-1)], -1)


def quantile(values):
    return values.kthvalue(math.ceil(0.95 * (len(values) + 1)), dim=0).values


def channel_score(x, m, cal):
    data, _ = extract(x, m)
    local, _ = score(data, cal)
    return local, system(local)
