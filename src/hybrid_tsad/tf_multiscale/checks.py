"""Check the original five reconstructions and suffix visibility before training."""

import math
import time
import torch
from ..lag_masked.data import write, digest
from ..tf_balance.sampling import batches
from ..conditional_local_events.checks import verify
from .model import (
    Model,
    ROOT,
    CFG,
    code,
    extract,
    SCALES,
    evaluation_masks,
)
from .train import schedule, previous, draw, permissions, diagnostics


@torch.no_grad()
def isolation(m, b):
    # Channel 0 can be constant on HAI. Probe a legal receiver, and test the no-edge case separately.
    x = b[:2].clone()
    x = x[:, [1, 0, *range(2, x.shape[1])]].contiguous()
    v = x.isfinite()
    raw, rows, *_ = m(x, v, detail=True)
    for j, n in enumerate(SCALES):
        mask = v.clone()
        mask[:, 0, -n:] = False
        a = x.clone()
        a[:, 0, -n:] += 11
        for z, u in [(a, v), (x, mask)]:
            _, other, *_ = m(z, u, detail=True)
            for key in m.states:
                for p, q in zip(rows[key][j][1:], other[key][j][1:]):
                    assert torch.equal(p[:, 0], q[:, 0]), (key, n)
        a = x.clone()
        a[:, 1:, -n:] += 4
        _, other, *_ = m(a, detail=True)
        for key in m.states:
            assert not torch.equal(other[key][j][2][:, 0], rows[key][j][2][:, 0])
        y = x.clone()
        y[:, 0, -n - 1] += 7
        if n in (4, 8):
            assert not torch.equal(m.own(x, v, n)[:, 0], m.own(y, v, n)[:, 0])
    flat = torch.ones_like(x)
    assert m(flat).isfinite().all() and m(flat * float("nan")).isfinite().all()
    assert not torch.equal(m(x + 3), raw)


@torch.no_grad()
def original(m, old, x):
    v = x.isfinite()
    assert v.all()
    oracle = previous.functions(old, x.mT.contiguous())
    a = m.own.views(x, v, 16)

    def diff(a, b):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
        return float((a - b).abs().max())

    out = dict(
        views=diff(a, torch.stack(oracle[:5])),
        mean=diff(a.mean(0), oracle[5]),
        end=diff((x[..., -1] - a[..., -1].mean(0)).abs().mean(1), oracle[6]),
    )
    mask = evaluation_masks(x.shape[1], "cuda")
    for n in SCALES:
        sequential = []
        for z in mask:
            hidden = torch.where(z[..., -1:], z, ~z)
            seen = (~hidden).repeat_interleave(16, -1).expand_as(x).clone()
            if n < 16:
                seen[..., 176 : 192 - n] = True
            seen[..., 192 - n :] = False
            y = x.masked_fill(~seen, 0.0)
            h = old.encoder(
                y.unflatten(-1, (12, 16)), output_hidden_states=False
            ).last_hidden_state
            sequential.append(
                (old.head(h).flatten(-2) + old.read.history(y, seen))[..., -n:]
            )
        out[str(n)] = diff(m.own.views(x, v, n), torch.stack(sequential))
    return out


def check():
    start = time.monotonic()
    assert not (ROOT / "plan.json").exists()
    torch.manual_seed(2025)
    ROOT.mkdir(exist_ok=True, parents=True)
    old = extract()
    src, p = schedule("A-MS")
    audit = {}
    for _ in batches(src.groups["fit"], audit):
        pass
    assert audit["hashes"]["R"] == CFG["old"]
    schedule("AR16")
    m = Model(["T0", "A16", "A-MS"], training="A-MS")
    tests = {}
    for d in range(2):
        b = draw(src, p, 0, d)[:2]
        tests[str(d)] = original(m, old, b)
        with torch.no_grad():
            v = b.isfinite()
            tf = m.tf(b, v)
            values, rows, *_ = m(b, detail=True)
            assert torch.equal(values[0, ..., 0], tf["local"])
            assert torch.equal(
                values[0, ..., 0].flatten(1).logsumexp(1)
                - math.log(4 * b.shape[1])
                + m.tf.bias,
                tf["system"],
            )
            assert torch.equal(values[0, :, :, [0, 1, 3]], values[1, :, :, [0, 1, 3]])
        isolation(m, b)
    tests["legacy"] = verify(m.tf)
    tests["extension"] = diagnostics(m, "A-MS", b)
    for key, parent in [("R16", "T0"), ("AR16", "A16")]:
        net = Model([key], training=key)
        permissions(net, key)
        with torch.no_grad():
            assert torch.equal(
                net(b), values[m.states.index(parent) : m.states.index(parent) + 1]
            )
        isolation(net, b)
        tests[key] = diagnostics(net, key, b)
    for key in ("R16", "AR16", "A-MS"):
        print(key, tests["extension" if key == "A-MS" else key]["gradient"])
    write(
        ROOT / "plan.json",
        dict(
            config=CFG,
            code=code(),
            extracted=digest(ROOT / "own16.pt"),
            checks=tests,
            hashes=audit["hashes"],
            seconds=time.monotonic() - start,
        ),
    )
    print("passed", tests["0"], tests["1"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
