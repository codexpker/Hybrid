"""Exact live mean, scalar precision and physical log determinant at target time."""

import torch
from .coherent_state import WIDTHS, mapping

SIZES = WIDTHS + (5, 1, 5, 25, 1)
WIDTH = sum(SIZES)
INCREMENT_WIDTH = WIDTH + 20
ENVELOPE_WIDTH = INCREMENT_WIDTH + 2


@torch.no_grad()
def extract(m, x):
    f, d, v, base, _ = m.components(x)
    c = m.coefficients(f)
    design = torch.cat((torch.ones_like(v[..., :1, :]), v), -2)
    r = x[:, 64:].mT - d - (c[..., None] * design).sum(-2)
    pd = base @ design.mT
    widths = WIDTHS + (16, 4) if m.version.startswith("increment_") else WIDTHS
    flat = [a.reshape(*c.shape[:2], n) for a, n in zip(f, widths, strict=True)]
    packed = torch.cat(
        (
            *flat,
            c,
            (r[..., None, :] @ base @ r[..., None])[..., 0],
            (r[..., None, :] @ pd).squeeze(-2),
            (design @ pd).flatten(-2),
            torch.linalg.slogdet(base).logabsdet[..., None],
        ),
        -1,
    ).contiguous()

    if hasattr(m, "envelope_arm"):
        return torch.cat(
            (
                packed,
                m.radius_sq.expand_as(packed[..., :1]),
                m.dispersion.expand_as(packed[..., :1]),
            ),
            dim=-1,
        )
    return packed


def evaluate(cache, w, details=False, *, density=False, without_peer=False):
    envelope = cache.shape[-1] == ENVELOPE_WIDTH
    if envelope:
        cache, radius, dispersion = cache.split((INCREMENT_WIDTH, 1, 1), dim=-1)
    incremental = cache.size(-1) == INCREMENT_WIDTH
    sizes = WIDTHS + (16, 4) + SIZES[len(WIDTHS) :] if incremental else SIZES
    *f, c0, q0, cross, gram, logdet = cache.split(sizes, -1)
    f[3] = f[3].unflatten(-1, (4, 4))
    f[7] = f[7].unflatten(-1, (4, 4))
    f[8] = f[8].unflatten(-1, (4, 2))
    if incremental:
        from .increment_model import unpack

        f[10] = f[10].unflatten(-1, (4, 4))
        c, logv, lv, alpha, g = unpack(f, w)
    else:
        c, logv, lv, alpha, g = mapping(f, w[:20].reshape(4, 5), w[20:])
    if envelope:
        from .response_envelope import multiplier

        own = torch.cat((lv[..., None], torch.zeros_like(c[..., 1:])), dim=-1)
        raw = c - own
        norm = (raw[..., None, :] @ gram.unflatten(-1, (5, 5)) @ raw[..., None])[
            ..., 0, 0
        ] * (-logv).exp()
        c = own + multiplier(norm, radius[..., 0])[..., None] * raw
        logv = logv + dispersion[..., 0].log()
    if without_peer:
        c = torch.cat((lv[..., None], torch.zeros_like(c[..., 1:])), -1)
    delta = c - c0
    q = (
        q0[..., 0]
        - 2 * (cross * delta).sum(-1)
        + (delta[..., None, :] @ gram.unflatten(-1, (5, 5)) @ delta[..., None])[
            ..., 0, 0
        ]
    ).clamp_min(0) * (-logv).exp()
    if density:
        return q, logdet[..., 0] - 8 * logv
    return (q, lv, alpha, g) if details else q


def check(seed, init, arm):
    from .operating_state import parent
    from .operating_adapt import score
    from .train import batches
    from .revision_tail import groups
    import numpy as np

    m, sha = parent(arm, seed, init)
    x = next(batches(groups("source")["select"], np.random.default_rng(8021), 8))
    f = extract(m, x).double()
    ref = m.double()
    try:
        errors = []
        for shift in (0, 0.045):
            w = torch.full(
                (44 if arm.startswith(("increment_", "envelope_")) else 36,),
                shift,
                device=x.device,
                dtype=torch.float64,
                requires_grad=True,
            )
            mu, p, *_ = ref.physical(x.double(), w)
            r = x[:, 64:].mT - mu
            q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0]
            ld = torch.linalg.slogdet(p).logabsdet
            qc, lc = evaluate(f, w, density=True)
            # Source features in the bank were originally extracted in float32.
            row = [shift]
            for fun in [
                lambda q, l: score(q, 1).mean(),
                lambda q, l: ((q - l) / 16).mean(),
                lambda q, l: ((12 * (q / 4).log1p() - l) / 16).mean(),
            ]:
                a, b = fun(q, ld), fun(qc, lc)
                g = torch.autograd.grad(a, w, retain_graph=True)[0]
                gc = torch.autograd.grad(b, w, retain_graph=True)[0]
                row.extend(
                    [
                        float((a - b).abs().detach() / (1 + a.abs().detach())),
                        float((g - gc).abs().max() / (1 + g.abs().max())),
                    ]
                )
            assert max(row[1:]) < 0.001, row
            errors.append(row)
    finally:
        ref.float()
    return dict(parent=sha, errors=errors)
