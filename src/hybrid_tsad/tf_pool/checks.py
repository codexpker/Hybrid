"""Before public inference, compare single and shared paths, source math and masks."""

import time
import sys
import torch
import numpy as np
from ..tf_multiscale.evaluate import select_data
from ..tf_multiscale.checks import isolation
from ..tf_multiscale import model as old
from ..tf_multiscale.scores import Scores as OldScores
from ..lag_masked.data import Source
from ..conditional_response.campaign import wait
from .common import folder, base, read, digest, write, check, V3
from .model import Model, STATES
from .scores import Engine, weak, evidence, paths, combine, add, system, ALL
from .inference import Endpoint


def math_test(z):
    bias = z.new_tensor(0.2)

    def both(x, vals):
        w = x.new_tensor(vals)
        return [combine(x, w, bias, p)[0] for p in (False, True)]

    a, b = both(z, [1, 0, 0, 0])
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, system(z[..., 0], bias))
    torch.testing.assert_close(*both(z, [0.8, 0.1, 0, 0]))
    t = z.clone()
    t[..., 1:] = 0.7
    torch.testing.assert_close(*both(t, [0.7, 0.1, 0.4, 0.2]))
    for j, w in [(1, [0, 0, 1, 0]), (2, [0, 0, 0, 1])]:
        val = both(z, w)[1]
        r = z[..., j].abs().mean((1, 2))
        torch.testing.assert_close(val, r.asinh() + bias)
        assert (((val[:, None] - val) * (r[:, None] - r)) >= 0).all()
    t = z.clone()
    t[..., 1:] = (
        t[..., 1:]
        .flatten(1, 2)[:, torch.randperm(z.size(1) * 4)]
        .reshape_as(t[..., 1:])
    )
    torch.testing.assert_close(both(t, [1, 0, 1, 1])[1], both(z, [1, 0, 1, 1])[1])
    x = z.new_tensor(
        [[[[10.0, 1.0, 0.0], [-10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]]
    )
    y = x.clone()
    y[..., 1] = x[..., 1].flip(-1)
    assert abs(both(x, [1, 0, 1, 1])[0] - both(y, [1, 0, 1, 1])[0]) > 0.5
    x[..., 0] = 1e6
    assert all(s.isfinite().all() for s in both(x, [1, 0, 1, 1]))
    x = z.new_ones(2, 3, 32)
    h = x.bool()
    rho = x[..., 0]
    a = evidence(x, h, rho)
    assert torch.equal(a, evidence(-x, h, rho))
    assert not evidence(x, h, rho * 0).any() and not evidence(x, ~h, rho).any()
    assert evidence(x * 1e20, h, rho).eq(1).all()
    y = x.clone()
    y[..., ::2] *= -1
    assert (a > evidence(y, h, rho)).all()
    h[..., ::2] = False
    assert torch.equal(
        evidence(x.masked_fill(~h, torch.nan), h, rho),
        evidence(x.masked_fill(~h, 0), h, rho),
    )


@torch.no_grad()
def run(seed):
    root = folder(seed)
    wait(root / "heads.json")
    start = time.monotonic()
    heads = read(root / "heads.json")
    assert heads["registration"] == check(seed)
    model = Model(seed, STATES)
    eng = Engine(model.tf.bias, heads)
    single = Endpoint(seed, "B3", False)
    if seed == 2025:
        legacy = old.Model(old.STATES)
        old_engine = OldScores(legacy.tf.bias, read(V3 / "frozen.json")["coeff"])
    stats = {}
    cal = []
    torch.manual_seed(seed)
    for dom, x in select_data(Source()):
        b = x[:4]
        isolation(single.m, b)
        z, rows, ref, _ = model(b, detail=True)
        a = paths(z)["back32"]
        math_test(a)
        assert torch.equal(single.m(b)[0], a)
        sy = eng(z, weak(ref))[0]
        assert torch.equal(sy["B2"], add(sy["B2"], 0, sy["W"]))
        assert torch.equal(single(b), sy["B3"])
        assert torch.equal(model.tf(b, b.isfinite())["system"], sy["T0.raw"])
        if seed == 2025:
            v = legacy(b)
            for k, t in zip(STATES, z):
                assert torch.equal(v[old.STATES.index(k)], t)
            assert torch.equal(old_engine(v)["back32"], sy["B0"])
        m = b.isfinite()
        m[:, 0, -1] = False
        test = single.m(b, m)[0]
        assert not test[:, 0, :, 1:].any()
        assert torch.equal(test, single.m(b.masked_fill(~m, torch.nan))[0])
        assert single(b, torch.zeros_like(m)).isfinite().all()
        error = float((single(b[:1]) - sy["B3"][:1]).abs().max())
        assert error < 0.002
        chunks = []
        for block in x.split(12):
            z, _, r, _ = model(block, detail=True)
            vals = eng(z, weak(r))[0]
            chunks.append(torch.stack([vals[k] for k in ALL], 1))
        panel = torch.cat(chunks).cpu().numpy()
        assert np.isfinite(panel).all()
        stats[dom] = dict(
            n=len(x), single_error=error, mean=dict(zip(ALL, panel.mean(0).tolist()))
        )
        cal.append(panel)
    all_data = np.concatenate(cal)
    thresholds = np.quantile(all_data, 0.95, axis=0)
    for d, m in zip(stats, cal):
        stats[d]["over"] = dict(zip(ALL, (m > thresholds).mean(0).tolist()))
    write(
        root / "frozen.json",
        dict(
            heads=digest(root / "heads.json"),
            weights={
                k: digest(base(seed) / k / "final.pt")
                for k in ("A-MS", "AR-MS", "AR16")
            },
            thresholds=dict(zip(ALL, thresholds.tolist())),
            select=stats,
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("passed", seed)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]))
