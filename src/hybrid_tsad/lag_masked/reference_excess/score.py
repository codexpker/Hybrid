"""Inference for the single same-edge reference contrast.

All inputs are already standardized, in arrival order, one row per W=192 window.
Neither event indices nor generator metadata are accepted. The old feature()
and the Time-G model are kept intact.
"""

import numpy as np
import torch

from ..guided_model import best, driver, statistics
from ..model import LAGS, evaluation_masks


def phi(d, m):
    """Masked coordinates. Counts include zeros in the fixed denominators."""
    return torch.stack(
        (
            d[..., -1].abs(),
            d.abs().mean(-1),
            d.sum(-1).abs() / 4,
            (d.diff(dim=-1).abs() * (m[..., 1:] & m[..., :-1])).mean(-1),
        ),
        -1,
    )


def coordinates(target, sender, support, a, b, mu, sd, rho):
    """Compute the signed difference *before* rectifying each view/channel/coordinate."""
    d_peer = ((target - a[..., None] - b[..., None] * sender) / sd[..., None]).clamp(
        -8, 8
    ) * support
    d_ref = ((target - mu[..., None]) / sd[..., None]).clamp(-8, 8) * support
    v = phi(d_peer, support)
    r = phi(d_ref, support)
    delta = v - r
    positive = delta.clamp_min(0)
    weight = rho.square()[..., None]
    return dict(
        delta=delta,
        positive=positive,
        new=weight * positive,
        old=weight * v,
        reference=weight * r,
        rho2=weight,
    )


def reduce_views(views):
    """Apply only to nonnegative evidence, with groups then channels on axes one and two."""
    local = views.mean(1)
    return local, local.square().mean(1).sqrt()


def feature(x, trace=None):
    """Same selected edge and marginal denominator as relation_evidence.feature."""
    batch, length, channels = x.shape
    if length != 192 or not x.is_floating_point():
        raise ValueError("Expected scaled floating point windows (B,192,C)")
    masks = evaluation_masks(channels, x.device)
    mask = torch.cat((masks, ~masks)).repeat_interleave(16, -1)
    valid = (~mask).expand(batch, -1, -1, -1).reshape(-1, channels, length)
    y = x.mT[:, None].expand(-1, 10, -1, -1).reshape(-1, channels, length) * valid
    index = (
        torch.arange(length, device=x.device)
        - torch.tensor(LAGS, device=x.device)[:, None]
    )
    _, edge, rho, count, beta, a = best(statistics(y, valid, index))
    sender, avail = driver(y, valid, index, edge)
    common = valid[..., :160] & avail[..., :160]
    prefix = y[..., :160]
    # Re-evaluate sy / den on the chosen edge only, as in conditional_validity.endpoint.
    mu = (prefix * common).sum(-1) / common.sum(-1).clamp_min(1)
    n = valid[..., :160].sum(-1).clamp_min(1)
    var = prefix.square().sum(-1) / n - (prefix.sum(-1) / n).square()
    sd = (var.clamp_min(0) * (1 - rho.square()) + 0.05**2).sqrt()

    def take(t):
        left, right = t.reshape(batch, 10, channels, -1).chunk(2, 1)
        return torch.where(masks[None, :, :, -1:], left, right)

    # In a degenerate all-invalid pool best() returns index 0 and rho=0.
    # Set its diagnostic support to zero as well, without fabricating an edge.
    ok = take(avail[..., -16:]) & take((rho != 0)[..., None])

    def select(z):
        return take(z[..., None]).squeeze(-1)

    local = coordinates(
        x.mT[:, None, :, -16:],
        take(sender[..., -16:]),
        ok,
        select(a),
        select(beta),
        select(mu),
        select(sd),
        select(rho),
    )
    f, u = reduce_views(local["new"])
    if trace is not None:
        trace.update(
            local,
            edge=select(edge),
            count=select(count),
            mu=select(mu),
            sd=select(sd),
            beta=select(beta),
            intercept=select(a),
            support=ok,
            sender=take(sender[..., -16:]),
            views=f,
        )
    return u


def relation(u, cfg):
    return (np.asarray(u, np.float64) / np.asarray(cfg["scale"], np.float64)).mean(-1)


def combined(base, u, cfg):
    return np.asarray(base, np.float64) + cfg["k"] * relation(u, cfg)


def require_config(config):
    if (
        config["method"] != "Excess"
        or config["weights"] != [0.25] * 4
        or config["stage"] != "GenericS"
    ):
        raise ValueError("The inference entry requires a frozen Excess configuration")
    if not (
        len(config["scale"]) == 4 and min(config["scale"]) >= 0.01 and config["k"] > 0
    ):
        raise ValueError("Invalid source scales")


@torch.inference_mode()
def infer(model, config, x):
    """Return T, unscaled branch R, final score and the fixed HAI threshold crossing."""
    from ..correspondence_predict import predict

    require_config(config)
    t = predict(model, x, masks=evaluation_masks(x.size(-1), x.device))[:, 0].double()
    u = feature(x).double()
    r = (u / u.new_tensor(config["scale"])).mean(-1)
    score = t + config["k"] * r
    return dict(Time=t, R=r, Excess=score, above=score > config["threshold"])


def infer_file(config_path, weights, xpath, destination):
    from pathlib import Path
    from ..relation_evidence_train import load_head

    model, config = load_head(config_path, weights)
    require_config(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    x = np.load(xpath, allow_pickle=False)
    if x.ndim != 3 or x.shape[1] != 192 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected finite standardized (B,192,C) observations")
    pieces = [
        infer(model, config, block.to(device))
        for block in torch.tensor(x, dtype=torch.float32).split(32)
    ]
    with Path(destination).open("xb") as stream:
        np.savez_compressed(
            stream,
            **{k: torch.cat([p[k] for p in pieces]).cpu().numpy() for k in pieces[0]},
        )
