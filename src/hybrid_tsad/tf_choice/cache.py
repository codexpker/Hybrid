"""A single frozen pass over each verified V11 FIT feature stream."""

import os, time, sys
import torch, numpy as np
from ..tf_five.adapt import state_id
from ..tf_five.training import save
from ..tf_adaptive import model as old
from .model import routes, score, Selector
from .plan import prior, ROOT, SRC, L, F, STATES, read, digest, write


@torch.no_grad()
def build(k):
    t = time.time()
    lock = read(ROOT / "lock.json")
    refs = lock["assets"][str(k)]

    def check():
        assert all(digest(prior.ROOT / f) == h for f, h in refs["prior_files"].items())

    check()
    d = ROOT / f"cache/{k}"
    d.mkdir(parents=True, exist_ok=True)
    source = prior.ROOT / f"cache/{k}/H0/data.pt"
    data = torch.load(source, map_location="cuda", weights_only=True)
    ep = old.Endpoint(k, L)
    fixed = old.Endpoint(k, F)
    raw = torch.load(prior.ROOT / "91220001.pt", map_location="cpu", weights_only=True)

    def ids():
        return [state_id(a) for a in (ep.net, ep.head, ep.scale)]

    start = ids()
    normal = []
    rows = []
    errors = []
    for i, (a, f, v, c, key) in enumerate(data):
        assert raw[i][1] == key
        p, z, ok = routes(ep.scale, ep.head, a, f, v, c)
        assert (
            ok.all()
            and z.shape == (len(p), 176)
            and torch.isfinite(z).all()
            and torch.isfinite(p).all()
        )
        if i % 5 < 2:
            normal.append(p[::3])
        if i < 5:
            b = raw[i][0].cuda()
            ref = torch.stack((fixed(b), ep(b), ep.net(b)), 1)
            torch.testing.assert_close(p, ref, atol=2e-5, rtol=1e-5)
            errors.append(float((p - ref).abs().max()))
            torch.testing.assert_close(c, old.pool(f, v))
        rows.append((p.cpu(), z.cpu(), key))
    normal = torch.cat(normal)
    assert len(normal) == 1920 and len(rows) == 1200 and start == ids()
    m = torch.tensor(
        np.quantile(normal.double().cpu().numpy(), 0.5, axis=0, method="linear"),
        dtype=torch.float32,
        device="cuda",
    )
    live = torch.ones(len(normal), dtype=torch.bool, device="cuda")
    for j, q in enumerate([1.0, 0.0]):
        target = normal[:, j] + (m[2] - m[j])
        torch.testing.assert_close(
            score(normal, m, q, live), target, atol=2e-6, rtol=1e-6
        )
        u = normal[:, j].double()
        b = u.quantile(0.95)
        shift = (m[2] - m[j]).double()
        assert torch.equal(u.argsort(stable=True), (u + shift).argsort(stable=True))
        assert torch.equal(u > b, u + shift > b + shift)
    assert torch.equal(score(normal, m, 0.5, ~live), normal[:, 2])
    for name in STATES:
        assert torch.equal(
            Selector(k, name).cuda()(z).sigmoid(), torch.full_like(p[:, 0], 0.5)
        )
    check()
    save(d / "data.pt", rows)
    write(
        d / "done.json",
        dict(
            seed=k,
            start=t,
            seconds=time.time() - t,
            sha=digest(d / "data.pt"),
            source=digest(source),
            frozen=start,
            lock=digest(ROOT / "lock.json"),
            centers=m.tolist(),
            normal=1920,
            errors=errors,
            code=digest(SRC / "model.py"),
            device=os.getenv("CUDA_VISIBLE_DEVICES"),
        ),
    )


if __name__ == "__main__":
    build(int(sys.argv[1]))
