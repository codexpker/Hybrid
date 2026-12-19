"""Same-window interventions on positive-lag neural values only."""

import torch
from torch.nn import functional as F
from ..conditional_local.detector import statistics, bands, LAGS
from ..tf_multiscale.model import raw_inputs
from .training import NS, grad


def slices(x, v, n, legal):
    def all_views(a):
        return torch.stack(
            [
                torch.stack(
                    [
                        a[
                            ...,
                            192 - n - d + (delta if d else 0) : 192
                            - d
                            + (delta if d else 0),
                        ]
                        for d in LAGS
                    ],
                    2,
                )
                for delta in (0, -1, 1)
            ]
        )

    raw = all_views(x)
    masks = all_views(v)
    common = masks.all(0)
    usable = common.any(-1)
    view = torch.where(usable[..., None], common, masks[0])
    data = torch.where(usable[..., None], raw, raw[0]).masked_fill(~view, 0)
    changed = (data[1:] != data[:1]).any(-1) & usable
    positive = torch.arange(7, device=x.device) > 0
    eligible = ((changed & positive).flatten(-2).unsqueeze(2) & legal).any(-1).all(
        0
    ) & v[..., -1]
    return data, view, eligible


def geometry(x, v):
    stats, ok, err = statistics(x, v, False)
    legal = ok & ~torch.eye(
        x.size(1), device=x.device, dtype=torch.bool
    ).repeat_interleave(7, 1)
    return stats, ok, err, legal


def valid_slots(b):
    x, v, *_ = raw_inputs(b, b.isfinite())
    legal = geometry(x, v)[-1]
    return torch.stack([slices(x, v, n, legal)[2] for n in NS], -1).sum((1, 2))


def relation(net, b, identical=False, details=False):
    x, v, s, clean, m = raw_inputs(b, b.isfinite())
    tf = net.m.tf
    stats, ok, err, legal = geometry(x, v)
    prepared = (tf.context(x, v, 32)[1], stats, ok, err)
    graph = tf.graph(x, v, reader=net.reader, prepared=prepared)
    A = graph[0]
    masks = []
    errors = []
    means = []
    coverage = []
    for n in NS:
        data, mask, valid = slices(x, v, n, legal)
        if identical:
            data = data[:1].expand_as(data)
        f, pool = bands(n, x)
        present = pool.sum(0) > 0
        own = (net.m.own(clean, v, n) - m) / s
        h = tf.own(x, v, n)[1]
        # The donor encoder is pointwise over channels and lags, with independent temporal convolutions.
        q = data.flatten(0, 1)
        vis = mask.expand(3, *mask.shape).flatten(0, 1)
        time = tf.local(q, vis)
        spec = tf.spectral(tf.transform(q), vis, n, f, pool)
        value = (
            net.reader.value(torch.cat([time.unsqueeze(-2).expand_as(spec), spec], -1))
            * present[:, None]
            * vis.any(-1)[..., None, None]
        )
        val = value.flatten(1, 2).unflatten(0, (3, len(b)))
        context = torch.einsum("bcsf,tbsfd->tbcfd", A, val)
        cond = torch.cat([h.expand(3, *h.shape), context.flatten(-2)], -1)
        # Last relative time coordinate equals zero at every length.
        mu = own[..., -1] + tf.time(F.pad(cond, (0, 1))).squeeze(-1)
        e = ((x[..., -1] - mu) * s[..., 0]).abs().asinh()
        errors.append(e)
        masks.append(valid)
        means.append(mu)
        coverage.append(
            ((A * mask.any(-1).flatten(1)[:, None, :, None]).sum(2) > 0) & present
        )
    E = torch.stack(errors, -1)
    mask = torch.stack(masks, -1)
    have = mask.any(-1)
    weights = (
        mask
        / mask.sum(-1, True).clamp_min(1)
        / have.sum(-1, True).clamp_min(1)[..., None]
    )
    pair = (F.softplus(E[0] - E[1:]) * weights).sum((-1, -2))
    weights_lag = A.unflatten(2, (-1, 7)).sum(2)
    active = legal.any(-1)
    denom = active.sum().clamp_min(1)
    diagnostic = torch.cat(
        [
            (E * weights).sum((-1, -2)).T,
            mask.sum((1, 2))[:, None],
            weights_lag[:, :, 0].mean(-1).sum(1, True)
            / active.sum(-1, True).clamp_min(1),
            torch.stack(coverage, 2).float().mean((1, 2)),
        ],
        1,
    )
    result = (pair.mean(0), diagnostic.detach())
    if details:
        return (*result, A, torch.stack(means, -1), pair, mask, denom)
    return result


def check_views(net, params):
    gen = torch.Generator(device="cuda").manual_seed(91219033)
    b = torch.randn(4, 8, 192, generator=gen, device="cuda")
    b[:, 4:, 8:] = 0.8 * b[:, :4, :-8] + 0.04 * b[:, 4:, 8:]
    out, _, A, mus, pair, valid, _ = relation(net, b, details=True)
    assert valid.all()
    _, rows, _, _ = net.m(b, detail=True)
    original = torch.stack([row[2][..., -1] for row in rows["back32"][:3]], -1)
    torch.testing.assert_close(original, mus[0], atol=2e-5, rtol=2e-5)
    eq = relation(net, b, identical=True)[0].mean()
    zero = grad(eq, params).norm()
    assert abs(float(eq.detach()) - 0.69314718) < 2e-6 and zero < 1e-6
    norms = []
    for direction in pair:
        parts = []
        for key in ("edge", "lag", "band"):
            partial = torch.autograd.grad(
                direction.mean(), list(net.reader[key].parameters()), retain_graph=True
            )
            parts.append(float(torch.cat([p.flatten() for p in partial]).norm()))
        assert min(parts) > 0
        norms.append(parts)
    # Verify the value slices with a clock, a missing observation and a fully absent intersection.
    clock = torch.arange(192, device=b.device).float().expand(1, 2, -1).clone()
    v = clock.isfinite()
    v[0, 0, 180] = False
    v[0, 1, 144:] = False
    data, vm, _ = slices(
        clock.masked_fill(~v, 0),
        v,
        16,
        torch.ones(1, 2, 14, device=b.device, dtype=torch.bool),
    )
    assert torch.equal(data[0, :, :, 0], data[1, :, :, 0]) and torch.equal(
        data[0, :, :, 0], data[2, :, :, 0]
    )
    assert data[:, 0, 0, 1, -1].tolist() == [190, 189, 191]
    assert not vm[0, 0, 1, 4:7].any() and not vm[0, 1, 1].any()
    assert not valid_slots(torch.ones_like(b)).any()
    mixed = b.clone()
    mixed[:, 0, -6] = float("nan")
    normal = net.m(mixed, detail=True)[1]["back32"]
    change = (
        relation(net, mixed, details=True)[3][0]
        - torch.stack([r[2][..., -1] for r in normal[:3]], -1)
    ).detach()
    return dict(
        delta0=float((original - mus[0]).detach().abs().max()),
        missing=float(change.abs().max()),
        identical=float(eq.detach()),
        zero_grad=float(zero),
        directional=norms,
    )
