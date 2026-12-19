"""Compare shared and single detector paths, including paired interventions."""

import sys, time
import torch
from .inference import Panel
from .plan import ROOT, write
from .training import Graph
from ..tf_pool.scores import weak, combine


@torch.no_grad()
def compare(panel, x, alt=None):
    scores = panel(x, alt)
    assert torch.isfinite(scores).all()
    checks = {}
    for key, model in panel.nets.items():
        if alt is None:
            s = model(x)
        else:
            z, r, ref, _ = model.m(x, detail=True)
            a, b, other, _ = model.m(x, alternate=alt, detail=True)
            for l, t in zip(r["back32"], b["back32"]):
                assert all(torch.equal(j, k) for j, k in zip(l[1:], t[1:]))
            assert torch.equal(z[..., 1:], a[..., 1:]) and torch.equal(
                ref.levels, other.levels
            )
            base = combine(a[0], model.w, model.m.tf.bias, True)[0]
            d = 0.0
            if model.head is not None:
                from .model import local_inputs

                d = model.head(*local_inputs(a[0], other, x.isfinite()))
            s = base + model.gamma * weak(ref)[0] + d
            torch.testing.assert_close(
                scores[:, panel.keys.index("sync." + key)],
                base + model.gamma * weak(other)[0] + d,
            )
        actual = scores[:, panel.keys.index(key)]
        torch.testing.assert_close(actual, s, atol=1e-5, rtol=1e-5)
        checks[key] = float((actual - s).abs().max())
    if alt is None:
        for h, l in [("B", "A"), ("D", "C")]:
            assert torch.equal(
                scores[:, panel.keys.index("off." + h + ".Z")],
                scores[:, panel.keys.index(l + ".Z")],
            )
        assert scores[:, panel.keys.index("diag.permute")].abs().max() < 2e-5
    return checks


@torch.no_grad()
def run(seed):
    torch.manual_seed(91219055)
    out = {}
    for c in (8, 38):
        b = torch.randn(2048 // c, c, 192, device="cuda")
        b[0, 1, 180:] = float("nan")
        b[1, 2, 12:] = 3
        panel = Panel(seed, controlled=c == 8)
        out[c] = compare(panel, b)
        if c == 8:
            out["alt"] = compare(panel, b, b.flip(0))
        graph = Graph(lambda x: (panel(x),), b)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(12):
            graph(b)
        torch.cuda.synchronize()
        print(
            c,
            (time.perf_counter() - start) / 12 / len(b),
            torch.cuda.max_memory_allocated(),
        )
    write(ROOT / f"check{seed}.json", out)


if __name__ == "__main__":
    run(int(sys.argv[1]))
