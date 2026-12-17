import copy
import torch
import numpy as np
from .detector import Detector, bands, shifted
from .own import SCALES
from .semantic_data import sample
from .loss import source, consistency


def check():
    torch.manual_seed(23)
    m = Detector().cuda().eval()
    x = torch.randn(3, 5, 192, device="cuda")
    with torch.no_grad():
        original = m(x, x.isfinite())
        for i, n in enumerate(SCALES):
            y = x.clone()
            y[:, 0, -n:] += 4
            o = m(y, y.isfinite())
            assert torch.equal(original["A"], o["A"])
            for j in (1, 2):
                assert torch.equal(original["rows"][i][j][:, 0], o["rows"][i][j][:, 0])
                assert not torch.equal(
                    original["rows"][i][j][:, 1], o["rows"][i][j][:, 1]
                )
            z = o["rows"][i][2]
            assert not z[..., [0, -1], 1].any()
            assert not torch.allclose(m.transform(o["rows"][i][1]), z)
            assert not torch.equal(o["e"][:, 0, i], original["e"][:, 0, i])
        assert not bands(4, x)[1][:, 1].any()
        assert torch.equal(shifted(x, 192, 8)[:, :, 6], x[..., 152:160])
        for a in (x[:, :1], x * float("nan")):
            out = m(a, a.isfinite())
            assert not out["A"].any() and out["system"].isfinite().all()
    rng = np.random.default_rng(7)
    assert not sample(None, rng, 2, kind="recovery").local_label[..., -1].any()
    b = sample(None, rng, 2, kind="early")
    assert b.local_label[..., -1].sum() == 4
    teacher = copy.deepcopy(m)
    assert abs(float(sum(consistency(m, teacher, x)[0]).detach())) < 1e-6
    m.train()
    assert not m.own.training
    loss = source(m, b)
    loss.backward()
    for module in [m.context, m.edge, m.spec, m.time, m.freq, m.compare, m.local]:
        assert any(
            p.grad is not None and p.grad.norm() > 0 for p in module.parameters()
        )
    assert all(p.grad is None for p in m.own.parameters())
    # Force confident predictions on a fixture to exercise the eligible branch.
    with torch.no_grad():
        e = teacher(x, x.isfinite())["e"][0, 0, 0]
        teacher.proto[1] = e
        teacher.proto[0] = -e
        m.proto.copy_(teacher.proto)
    parts, counts = consistency(m, teacher, x)
    assert torch.autograd.grad(sum(parts), m.compare[-1].weight)[0].norm() > 0
    print("passed", counts.tolist(), torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    check()
