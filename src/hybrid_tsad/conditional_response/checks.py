import copy
import time
import numpy as np
import torch
from ..conditional_local.evaluate import Score
from ..conditional_local_events.checks import verify
from ..conditional_local.own import SCALES
from .features import features, spectral
from .train import ROOT, attach, load, initialize, Source, write, sample, source


@torch.no_grad()
def wiring(m):
    x = torch.randn(2, 5, 192, device="cuda")
    a = m(x, x.isfinite())
    results = {}
    for mode in ("T", "TF"):
        net = attach(copy.deepcopy(m), mode)
        b, ref = net._run(x, x.isfinite(), diagnostic=True)
        for name in ("A", "e", "local", "system"):
            assert torch.equal(a[name], b[name])
        for i, n in enumerate(SCALES):
            for j in range(3):
                assert torch.equal(a["rows"][i][j], b["rows"][i][j])
            z = x.clone()
            z[:, 0, -n:] += 2
            o, r = net._run(z, x.isfinite(), diagnostic=True)
            for key in ("sender", "lag", "levels", "prediction"):
                assert torch.equal(getattr(r, key)[:, 0], getattr(ref, key)[:, 0])
            assert torch.equal(a["A"], o["A"])
            for j in (1, 2):
                assert torch.equal(a["rows"][i][j][:, 0], o["rows"][i][j][:, 0])
        results[mode + "_zero_max"] = float((b["system"] - a["system"]).abs().max())
    for z in (x[:, :1], x * 0, x * float("nan")):
        out, r = net._run(z, z.isfinite(), diagnostic=True)
        assert not features(r, 32, True).any() and out["system"].isfinite().all()
    # Dyadic drive gives identical normalized senders under integer translations.
    drive = torch.randint(-8, 9, (200,), device=x.device).float() / 4
    u = torch.stack([drive[8:], 0.8 * drive[:-8] + 2.4])
    z = torch.stack([u, u.clone(), u.clone()])
    z[1, 0] += 3
    z[2, 1] *= -1
    out, r = net._run(z, z.isfinite(), diagnostic=True)
    assert (r.sender[:, 1] == 0).all() and (r.lag[:, 1] == 8).all()
    torch.testing.assert_close(r.peer[:, 1], drive[-40:-8] + z[:, 0, :1] - drive[8])
    assert r.z[:, 1].abs().max() < 1e-4
    torch.testing.assert_close(r.levels[:, 1, 4].sinh(), x.new_tensor([0.8, 0.8, -0.8]))
    diff = (r.levels[0, 1, 3].sinh() - r.levels[1, 1, 3].sinh()).item()
    assert abs(diff - 2.4) < 1e-5
    torch.testing.assert_close(out["e"][0, 1], out["e"][1, 1], atol=3e-5, rtol=1e-4)
    results.update(
        intercept_delta=diff,
        max_abs_z=float(r.z[:, 1].abs().max()),
        old_e_delta=float((out["e"][0, 1] - out["e"][1, 1]).abs().max()),
    )
    z[0, 0, -9] = float("nan")
    z[1, 1, -32:] = float("nan")
    _, r = net._run(z, z.isfinite(), diagnostic=True)
    f = features(r, 8, True)
    assert f[0, 1, 8] == 0.875 and not f[0, 1, 76:].any()
    assert f[1, 1, 8:].abs().max() == 0 and f.isfinite().all()
    assert not features(r, 32, False)[..., 76:].any()
    for n in SCALES:
        p = torch.eye(n, device="cuda")[[1, 2]]
        s = spectral(p[:1], p[1:], torch.ones(1, device="cuda", dtype=torch.bool))[0]
        f = np.fft.rfftfreq(n)
        A, B = np.fft.rfft(p.cpu().numpy(), norm="ortho")
        expected = np.zeros((4, 4))
        for i, keep in enumerate(
            [f == 0, (f > 0) & (f <= 0.125), (f > 0.125) & (f <= 0.25), f > 0.25]
        ):
            if keep.any():
                d = 2 * keep.sum() / n + 1e-6
                expected[i] = [
                    ((abs(A - B) ** 2)[keep]).sum() / d,
                    2 * (A * B.conj())[keep].imag.sum() / d,
                    0,
                    1,
                ]
        np.testing.assert_allclose(s.cpu(), expected, atol=2e-6)
        assert not spectral(
            p * 0, p * 0, torch.ones(2, device="cuda", dtype=torch.bool)
        ).any()
    return results


@torch.no_grad()
def graph_test(m):
    m.eval()
    score = Score(m, 8)
    diffs = []
    for n in (score.batch, 39, score.batch):
        x = torch.randn(n, 192, 8, device="cuda")
        out = m(x.mT.contiguous(), x.mT.contiguous().isfinite())
        eager = torch.cat(
            [out["system"][:, None], out["local"].logsumexp(-1) - np.log(4)], -1
        )
        replay = score(x)
        torch.testing.assert_close(replay, eager, atol=3e-4, rtol=2e-5)
        diffs.append(float((replay - eager).abs().max()))
    return max(diffs)


def run():
    start = time.monotonic()
    torch.manual_seed(2025)
    m = load("P")
    results = wiring(m)
    results["graph_P"] = graph_test(m)
    groups = Source().groups["fit"]
    initial = None
    for mode in ("T", "TF"):
        net, anchor, identity = initialize(groups, mode)
        assert initial in (None, identity)
        initial = identity
        verify(net)
        b = sample(groups, np.random.default_rng(999), 2)
        source(net.train(), b).backward()
        grad = net.response.weight.grad
        assert grad[:, :76].norm() > 0 and (grad[:, 76:].norm() > 0).item() == (
            mode == "TF"
        )
        assert net.edge[0].weight.grad.norm() > 0 and not net.own.training
        assert all(p.grad is None for p in net.own.parameters())
        results[mode + "_grad"] = [
            float(grad[:, :76].norm()),
            float(grad[:, 76:].norm()),
        ]
        with torch.no_grad():
            net.response.weight.copy_(0.01 * grad)
        results["graph_" + mode] = graph_test(net)
    results.update(initial=initial, seconds=time.monotonic() - start)
    write(ROOT / "checks.json", results)
    print(results)


@torch.no_grad()
def replay():
    """Additional checks using final weights, with no optimizer or label access."""
    torch.manual_seed(2025)
    start = time.monotonic()
    drive = torch.randint(-8, 9, (200,), device="cuda").float() / 4
    u = torch.stack([drive[8:], 0.8 * drive[:-8] + 2.4])
    x = torch.stack([u, u.clone()])
    x[1, 0] += 3
    p = load("P")
    changes = []

    def capture(module, inputs):
        f = inputs[0]
        changes.append(float((f[0, 1] - f[1, 1]).abs().max()))

    handle = p.compare[0].register_forward_pre_hook(capture)
    p(x, x.isfinite())
    handle.remove()
    assert len(changes) == 4 and max(changes) < 3e-5
    results = dict(parent_input_max=changes)
    for mode in ["P", "T", "TF"]:
        model = load(mode)
        results[mode] = graph_test(model)
        verify(model)
        if mode == "P":
            continue
        # Identical nonconstant channels tie at the first eligible sender, lag zero.
        z = drive[None, None, :192].expand(1, 3, -1).contiguous()
        _, r = model._run(z, z.isfinite(), diagnostic=True)
        assert r.sender.tolist() == [[1, 0, 0]] and not r.lag.any()
        mask = z.isfinite()
        mask[:, :, 47:160] = False
        _, r = model._run(z, mask, diagnostic=True)
        assert not r.ok.any()
        mask[:, :, 47] = True
        _, r = model._run(z, mask, diagnostic=True)
        assert r.ok.all()
    results.update(
        seconds=time.monotonic() - start, peak_bytes=torch.cuda.max_memory_allocated()
    )
    write(ROOT / "replay.json", results)
    print(results)


if __name__ == "__main__":
    torch.set_num_threads(1)
    import sys

    replay() if "--replay" in sys.argv else run()
