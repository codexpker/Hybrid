"""Information and optimization witnesses for the innovation task."""

import torch
import numpy as np
from .operating_state import fresh, output_root
from .train import batches, write
from .revision_tail import groups
from .coherent_cache import evaluate, extract
from .operating_adapt import score


def run():
    m = fresh("increment_full", 2025)
    x = next(batches(groups("source")["fit"], np.random.default_rng(13802), 6))
    y = x.clone()
    y[:, 64:, 1] += 17
    a = m.parts(x)
    b = m.parts(y)
    fields = [a[i][:, 1] - b[i][:, 1] for i in (0, 1, 2, 3, 4, 6, 7, 8)]
    iso = max(float(t.detach().abs().max()) for t in fields)
    assert iso == 0
    z = x.clone()
    z[:, :64, 1] += 2
    az = m.parts(z)
    level_shift = float(
        ((a[1] - a[9])[:, 1] - (az[1] - az[9])[:, 1]).abs().max().detach()
    )
    distorted = x.clone()
    distorted[:, :64, 1] = x[:, :64, 1].flip(1) * 3 + 7
    scene_error = float(
        (a[5][0][:, 1] - m.parts(distorted)[5][0][:, 1]).abs().max().detach()
    )
    assert scene_error == 0 and level_shift < 1e-4
    cache = extract(m, x)
    losses = []
    checks = []
    for teacher in (False, True):
        m.zero_grad()
        loss = m.source_loss(x, teacher)
        loss.backward()
        grads = [p.grad.norm().item() for p in m.parameters() if p.grad is not None]
        assert np.isfinite(grads).all() and max(grads) > 0
        losses.append(float(loss.detach()))
    for v in (0.0, 0.045):
        w = torch.full((44,), v, device=x.device, requires_grad=True)
        mu, p, *_ = m.physical(x, w)
        r = x[:, 64:].mT - mu
        direct = (r[..., None, :] @ p @ r[..., None])[..., 0, 0]
        q, ld = evaluate(cache, w, density=True)
        for fun in [
            lambda q, l: score(q, 1).mean(),
            lambda q, l: ((q - l) / 16).mean(),
            lambda q, l: ((12 * (q / 4).log1p() - l) / 16).mean(),
        ]:
            aa = fun(direct, torch.linalg.slogdet(p).logabsdet)
            bb = fun(q, ld)
            g, h = [torch.autograd.grad(t, w, retain_graph=True)[0] for t in (aa, bb)]
            err = float((g - h).abs().max() / (1 + g.abs().max()))
            assert (
                err < 1e-3
                and g[36:].abs().max() > 0
                and (aa - bb).abs() < 1e-3 * (1 + aa.abs())
            )
            checks.append(err)
    write(
        output_root("increment_full") / "preflight.json",
        dict(
            isolation=iso,
            excluded_state=scene_error,
            state_shift=level_shift,
            source_objectives=losses,
            gradient_errors=checks,
        ),
    )


if __name__ == "__main__":
    run()
