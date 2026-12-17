import numpy as np
import torch
from .detector import Detector, normalize, SCALES
from .events import sample, PHASES
from ..conditional_local.loss import source


def verify(m, device="cuda"):
    m.eval()
    x = torch.arange(192, device=device).float().remainder(8).expand(2, 3, -1).clone()
    y = x + 3
    v = x.isfinite()
    with torch.no_grad():
        assert torch.equal(normalize(x, v)[0], normalize(y, v)[0])
        a = m(x, v)
        b = m(y, v)
        dif = (a["e"] - b["e"]).abs().amax(-1)
        assert (dif > 0).all()
        assert torch.equal(b["e"][..., -4], y[..., -1, None].asinh().expand_as(dif))
        for i, n in enumerate(SCALES):
            z = x.clone()
            z[:, 0, -n:] += 2
            out = m(z, v)
            assert torch.equal(a["A"], out["A"])
            for j in [1, 2]:
                assert torch.equal(a["rows"][i][j][:, 0], out["rows"][i][j][:, 0])
                assert not torch.equal(a["rows"][i][j][:, 1], out["rows"][i][j][:, 1])
        assert m(x * float("nan"), v)["system"].isfinite().all()
        return dict(
            min_e_change=float(dif.min()),
            system_change=float((a["system"] - b["system"]).abs().mean()),
        )


def check():
    torch.manual_seed(2025)
    m = Detector().cuda()
    print(verify(m))
    rng = np.random.default_rng(87)
    seen = set()
    for i in range(2, 62, 3):
        b = sample(None, rng, i)
        for label, meta in zip(b.local_label.cpu().numpy(), b.edit_metadata):
            kind = meta["kind"]
            seen.add(kind)
            assert label[:, -1].max() == int(kind not in ("recovery", "normal"))
            if kind == "full":
                assert label[meta["r"]].all()
            if kind == "prefix":
                assert 0 < label[meta["r"], :160].sum() < 160
            if kind == "start":
                assert not label[:, :160].any()
            if kind == "weak":
                assert label.sum() == 8 and np.isclose(
                    abs(meta["amplitude"]), 0.35 * meta["sigma"]
                )
        if b.edit_metadata[2]["kind"] == "late":
            d, r = [b.edit_metadata[0][k] for k in ("d", "r")]
            assert torch.equal(b.x[0, d], b.x[2, d]) and torch.equal(
                b.x[1, d], b.x[3, d]
            )
            assert torch.equal(b.x[0, r], b.x[3, r]) and torch.equal(
                b.x[1, r], b.x[2, r]
            )
            assert not b.local_label[:4, d].any()
    assert set(PHASES + ("early", "late", "weak", "normal")) <= seen
    loss = source(m.train(), b)
    loss.backward()
    assert m.compare[0].weight.grad[:, -135:].norm() > 0
    assert not m.own.training and all(p.grad is None for p in m.own.parameters())
    print("passed", float(loss.detach()))


if __name__ == "__main__":
    check()
