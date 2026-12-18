import torch
from torch.nn import functional as F
from .own import SCALES


def source(model, batch):
    return source_from_output(model, batch, model(batch.x, batch.observed))


def source_from_output(model, batch, o):
    y = batch.local_label[..., -1]
    sys = y.amax(1)
    bce = F.binary_cross_entropy_with_logits
    loc = bce(o["local"], y.unsqueeze(-1).expand_as(o["local"]), reduction="none").mean(
        -1
    )
    valid = o["v"][..., -1]

    def mean(x, m):
        return (x * m).sum() / m.sum().clamp_min(1)

    local = sum(mean(loc, valid & (y == k)) for k in (0, 1)) * 0.5
    total = bce(o["system"], sys) + local * (model.arm != "global")
    for n, (_, mu, z) in zip(SCALES, o["rows"]):
        target = o["x"][..., -n:]
        allowed = o["v"][..., -n:].all(-1)
        allowed = allowed & (batch.local_label[..., -n:].sum((1, 2)) == 0)[:, None]
        inverse = (
            z.flatten(-2)[..., 1:-1]
            if model.arm == "time"
            else torch.fft.irfft(torch.view_as_complex(z.contiguous()), norm="ortho")
        )
        pred = (target - mu).square().mean(-1) + (
            model.transform(target) - z
        ).abs().mean((-1, -2))
        total = (
            total + mean(0.1 * pred + 0.01 * (inverse - mu).abs().mean(-1), allowed) / 4
        )
    return total


def consistency(student, teacher, x):
    v = x.isfinite()
    with torch.no_grad():
        q = teacher(x, v)["local"].sigmoid()
    s = student(x, v)["local"]
    kl = F.binary_cross_entropy_with_logits(
        s, q, reduction="none"
    ) - F.binary_cross_entropy(q, q, reduction="none")
    masks = [(q <= 0.2) & v[..., -1:], (q >= 0.8) & v[..., -1:]]
    counts = torch.stack([m.sum() for m in masks])
    parts = [(kl * m).sum() / counts.sum().clamp_min(1) for m in masks]
    return parts, torch.cat([counts, (s.numel() - counts.sum()).view(1)])
