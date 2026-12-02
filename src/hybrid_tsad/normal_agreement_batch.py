"""Independent window orders and complementary copy masks, batched on the device."""

import numpy as np
import torch
from torch_frft import frft_module as fractional
from .unified_lag_edge_cached import history_features
from .normal_agreement import FLOOR, SPAN, reference


def transform(signal, orders, sign):
    # Orders from sigmoid lie in [0,1]. Use upstream interpolation and chirp kernels.
    a = sign * orders
    if torch.any(orders == 0):
        return torch.stack([fractional.frft(x, y, dim=-1) for x, y in zip(signal, a)])
    n = signal.shape[-1]
    up = fractional._bizinter(signal, dim=-1)
    pad = torch.zeros_like(signal)
    padded = torch.cat((pad, up, pad), -1)
    short = orders < 0.5
    if short.any():
        # Use the same CPU scalar as the single-window upstream integer pre-rotation.
        padded[short] = fractional._corefrmod2(
            padded[short], torch.tensor(float(sign)), dim=-1
        )
    a = a - sign * short.to(a.dtype)
    result = torch.vmap(lambda x, y: fractional._corefrmod2(x, y, dim=-1))(padded, a)
    answer = result[..., n : 3 * n : 2].contiguous()
    answer[..., 0] *= 2
    return answer


def local_reconstruction(net, seq, mask, initial=False, exact_context=False):
    B, _, C = seq.shape
    x = seq[:, -100:].transpose(1, 2)
    # The native order network receives one mean trace per window.
    base = torch.stack([net.native.net(s.mean(0)).squeeze() for s in x])
    if initial:
        order = torch.logit(base, eps=1e-6).sigmoid()
    else:
        if exact_context:
            parts = [net.history(s[:, :-100]) for s in seq.split(1)]
            mem = torch.stack([m.flatten(0, 1) for m, _ in parts])
            own = torch.stack([o for _, o in parts])
        else:
            mem, own = history_features(net, seq[:, :-100], memory=True)
        order = (
            torch.logit(base, eps=1e-6)
            + net.order_offset(own.mean(1)).squeeze(-1).tanh()
        ).sigmoid()
    z = transform(x.to(torch.complex64), order, 1)

    def project(data, module):
        y = module(data.unfold(-1, 5, 5))
        return (
            y[:, None]
            .expand(-1, 10, -1, -1, -1)
            .masked_fill(mask[None, ..., None], 0)
            .flatten(0, 2)
        )

    reps = net.native.encoder(
        project(z.real, net.native.real_input_embed),
        project(z.imag, net.native.imag_input_embed),
        order.repeat_interleave(10 * C),
    )
    if not initial:
        query = (
            net.query(torch.cat((reps.real, reps.imag), -1)).reshape(B, 10, C, 20, -1)
            + own[:, None, :, None]
        )
        read = net.cross(query.flatten(1, 3), mem, mem, need_weights=False)[0]
        r, i = net.output(read).reshape(B * 10 * C, 20, -1).chunk(2, -1)
        reps = reps + torch.complex(r, i)
    decoded = net.native.decoder(reps).reshape(B, 10 * C, 100)
    local = (
        transform(decoded, order, -1)
        .abs()
        .reshape(B, 10, C, 100)[..., -SPAN:]
        .transpose(-1, -2)
        .double()
    )
    return local.mean(1), local.var(1, correction=1)


def local_fields(seq, mu, var):
    # Use the archived reference implementation. Ties can change a selected
    # edge if device reductions reassociate its small covariance terms.
    x = seq[:, -SPAN:].double()
    rows = []
    for a in seq.double().cpu().numpy():
        ref = reference(a[:-100])
        rows.append(np.arcsinh(ref.residual(a[-100:])[1][-SPAN:] / ref.scale))
    h = torch.as_tensor(np.stack(rows), device=seq.device)
    return torch.stack(
        (((x - mu) / (var + FLOOR**2).sqrt()).asinh(), var.log1p(), h), -1
    ), torch.stack((x.asinh(), x.square().log1p(), h), -1)


def moments(features, cfg):
    z = (features - features.new_tensor(cfg["mu"])) / features.new_tensor(cfg["sd"])
    # Gram of [1,T1,T2,H]; symmetric 4x4 per receiver, no time/copy bank.
    x = torch.cat((torch.ones_like(z[..., :1]), z), -1).transpose(1, 2)
    return x.transpose(-1, -2) @ x / SPAN


def receiver(g, theta, variance):
    v = torch.cat((-theta, theta.new_ones(1))).to(g)
    return ((g @ v) * v).sum(-1).clamp_min(0) / variance


def endpoint(g, theta, variance):
    return receiver(g, theta, variance).amax(-1)
