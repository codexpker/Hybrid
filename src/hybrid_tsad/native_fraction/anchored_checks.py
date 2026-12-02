"""Input isolation, full zero-reference identity and optimizer path checks."""

import numpy as np
import torch
from .train import batches, write
from .revision_tail import groups
from .receiver_score import simple, calibrate
from .reference_score import local, pool
from .anchored_model import AnchoredReceiver, physical_energy, visible_weights
from .anchored_cross import packed, fit_refs, OUT


@torch.no_grad()
def diagnostic(m, x):
    f = m.fields(x)
    mu = m.mean(f)
    r = x[:, 64:].transpose(1, 2) - mu
    q = physical_energy(r, f[7], f[8])
    return packed(q, f[9]), mu, f


def main():
    torch.manual_seed(38172)
    m = AnchoredReceiver("endpoint").cuda()
    m.init_stats("source")
    x = next(batches(groups("source")["select"], np.random.default_rng(78013), 32))
    simple_model, var = simple("source")
    h, y = x.transpose(1, 2).split((64, 8), -1)
    z, mu, f = diagnostic(m, x)
    base = simple_model.normal_mean(h, h[..., -1:]).expand_as(y)
    q = (y - base).square().sum(-1) / f[8]
    ref = fit_refs(lambda w: {"zero": (diagnostic(m, w)[0],)}, ["zero"])["zero"]
    orig = calibrate("simple", 2025, "source", "fresh")
    diff = np.max(abs(np.array(ref["scales"]) - np.array(orig["scales"])))
    oldscore = pool(local(packed(q, f[9]), orig))
    err = np.max(abs(pool(local(z, ref)) - oldscore))
    pm = float((f[7] - torch.eye(8, device=x.device)).abs().max())
    md = float((mu - base).abs().max())
    assert md < 3e-6 and pm == 0 and err < 1e-4 and diff < 1e-5, (md, pm, err, diff)
    with torch.no_grad():
        for layer in [m.precision_head[-1], m.decode[-1], m.mean_map]:
            layer.weight.normal_(0, 0.03)
    a = m.fields(x)
    w = x.clone()
    w[:, 64:, 1] += 100
    b = m.fields(w)
    changes = [
        (m.mean(a)[:, 1] - m.mean(b)[:, 1]).abs().max(),
        (a[7][:, 1] - b[7][:, 1]).abs().max(),
        (a[3][:, 1] - b[3][:, 1]).abs().max(),
        (a[10] - b[10]).abs().max(),
    ]
    assert max(changes) == 0
    mse, nll = m.losses(x)
    m.zero_grad()
    nll.backward()
    shared = sum(
        p.grad.abs().sum().item()
        for n, p in m.named_parameters()
        if not n.startswith("precision_head") and p.grad is not None
    )
    prec = sum(
        p.grad.abs().sum().item()
        for p in m.precision_head.parameters()
        if p.grad is not None
    )
    m.zero_grad()
    m.losses(x)[0].backward()
    mean = sum(
        p.grad.abs().sum().item()
        for n, p in m.named_parameters()
        if not n.startswith("precision_head") and p.grad is not None
    )
    assert (
        shared == 0
        and prec > 0
        and mean > 0
        and all(p.grad is None for p in m.precision_head.parameters())
    )
    visibility = {}
    with torch.no_grad():
        for mode in ("history", "endpoint"):
            m.peer_now = mode == "endpoint"
            for panel, window in (("multivariate", x), ("singleton", x[:, :, :1])):
                f = m.fields(window)
                mask = f[4]
                prob = visible_weights(f[3], m.lag_bias, mask)
                assert torch.all(prob[~mask] == 0)
                discrepancy = (prob.sum(-2) - mask.any(-2).float()).abs().max().item()
                assert discrepancy < 5e-7
                visibility[mode + "_" + panel] = dict(
                    max_mass_error=discrepancy, abstained=int((~mask.any(-2)).sum())
                )
    write(
        OUT / "checks.json",
        dict(
            visibility=visibility,
            zero_mean=md,
            zero_shape=pm,
            normal_calibration_max_change=diff,
            system_max_change=float(err),
            hidden_max_change=0,
            precision_loss_to_shared=shared,
            precision_loss_to_precision=prec,
            mean_loss_to_shared=mean,
        ),
    )


if __name__ == "__main__":
    main()
