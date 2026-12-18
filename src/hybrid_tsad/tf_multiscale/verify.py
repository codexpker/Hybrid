"""Source-only mathematical checks independent of target metrics. No optimizer steps."""

import time
import torch
from ..lag_masked.data import write, Source
from .model import Model, ROOT, raw_inputs, STATES, SCALES
from .train import losses, denom, Micro, vector
from .readout import system, adjusted
from .scores import parameters, Scores, MAIN, TF


def grad_check(key, domains):
    m = Model([key], training=key)
    p = list(m.target(key).parameters())
    workers = [Micro(m, key, x) for x in domains]
    m.zero_grad(set_to_none=False)
    for run, b in zip(workers, domains):
        run(b)
    micro = vector(p, True)
    m.zero_grad(set_to_none=False)
    for x in domains:
        (0.5 * (losses(m, key, x) / denom(key, x)).mean()).backward()
    full = vector(p, True)
    torch.testing.assert_close(micro, full, atol=2e-5, rtol=2e-5)
    return dict(
        max=float((micro - full).abs().max()),
        relative=float((micro - full).norm() / full.norm()),
    )


@torch.no_grad()
def verify(net, b):
    v = b.isfinite()
    x, _, s, raw, m = raw_inputs(b, v)
    z, rows, _, _ = net(b, detail=True)
    engine = Scores(net.tf.bias, parameters())
    sy = engine(z)
    assert torch.equal(sy[TF], net.tf(b, v)["system"])
    for ix, k in enumerate(STATES):
        for j, n in enumerate(SCALES):
            _, own, mu, freq = rows[k][j]
            assert freq[..., 0, 1].eq(0).all() and freq[..., -1, 1].eq(0).all()
            for i, w in enumerate((own, mu), 1):
                expected = (
                    raw[..., -1] - m[..., 0] - s[..., 0] * w[..., -1]
                ).masked_fill(~v[..., -1], 0)
                torch.testing.assert_close(
                    z[ix, :, :, j, i], expected, atol=2e-5, rtol=2e-5
                )
            if k in ("A-MS", "AR-MS"):
                torch.testing.assert_close(
                    own * s + m, net.own(raw, v, n), atol=2e-5, rtol=2e-5
                )
        for kind in ("Cal", "ResMS", "Res4", "Res16"):
            w = torch.tensor([1.0, 0.0, 0.0, 0.0], device=b.device)
            assert torch.equal(
                system(adjusted(z[ix], w, kind), net.tf.bias), sy[k + ".raw"]
            )
    assert torch.equal(sy["T0.fixed"], sy["T0.ResMS"])
    masked = b.clone()
    masked[:, 1, -1] = torch.nan
    masked[:, 1, 10:70] = torch.nan
    zz = net(masked)
    assert zz[:, :, 1, :, 1:].eq(0).all() and engine(zz)[MAIN].isfinite().all()
    hidden = b.clone()
    hidden[:, 1, 160:176] += 7
    _, other, *_ = net(hidden, detail=True)
    for k in STATES:
        for a, c in zip(rows[k][-1][1:], other[k][-1][1:]):
            assert torch.equal(a[:, 1], c[:, 1])
    shifted = net(b + 2)
    delta = (shifted[..., 0] - z[..., 0]).abs().flatten(1).mean(1)
    assert (delta > 0).all()
    return dict(zip(STATES, delta.tolist()))


if __name__ == "__main__":
    t = time.monotonic()
    torch.set_num_threads(1)
    from .evaluate import select_data

    data = {k: b[:8].contiguous() for k, b in select_data(Source())}
    net = Model(STATES)
    result = {k: verify(net, b) for k, b in data.items()}
    grad = {
        k: grad_check(k, list(data.values())) for k in ("A-MS", "R16", "AR16", "AR-MS")
    }
    write(
        ROOT / "verify.json",
        dict(
            grad=grad,
            shift=result,
            seconds=time.monotonic() - t,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print(grad)
