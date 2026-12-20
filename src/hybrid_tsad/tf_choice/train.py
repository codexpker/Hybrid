"""One matched trajectory. Pair preference has a fixed denominator including agreements."""

import sys, time, os
import torch, numpy as np
from torch.nn import functional as N
from ..tf_adaptive.train import pairs, cross
from ..tf_five.training import save
from ..tf_five.adapt import state_id
from ..tf_five.stream import objective
from .model import center, Selector, score
from .plan import ROOT, SRC, cfg, read, write, digest, jobs

PREF = cfg()["pref"]


def preference(p, g, kind):
    width = 3 if kind < 3 else 4
    a, n = PREF[kind]
    z = p.view(-1, width, 3)
    wins = 0.5 + 0.5 * torch.sign(z[:, a, :2] - z[:, n, :2])
    margin = wins[..., 0] - wins[..., 1]
    target = (margin > 0).float()
    b = g.view(-1, width)
    left = N.binary_cross_entropy_with_logits(b[:, a], target, reduction="none")
    right = N.binary_cross_entropy_with_logits(b[:, n], target, reduction="none")
    loss = (margin.abs() * (left + right) * 0.5).mean(1).mean()
    return loss, [
        wins[..., 0].mean(),
        wins[..., 1].mean(),
        (margin != 0).float().mean(),
        (margin > 0).float().mean(),
        (margin < 0).float().mean(),
        margin.abs().mean(),
    ]


def unit():
    for task, (a, n) in enumerate(PREF):
        size = 3 if task < 3 else 4
        p = torch.zeros(2, size, 3)
        p[0, a, 0] = 1
        p[0, a, 1] = -1
        p[1, a, 1] = 1
        g = torch.zeros(2 * size, requires_grad=True)
        y, _ = preference(p, g, task)
        torch.testing.assert_close(
            y, torch.tensor(0.75 * np.log(2), dtype=torch.float32)
        )
        u = torch.autograd.grad(y, g)[0].reshape(2, size)
        assert u[0, a + n].max() < 0 and u[1, a + n].min() > 0
        assert preference(p * 0, g, task)[0] == 0


def norm(loss, net):
    gs = torch.autograd.grad(loss, list(net.parameters()), retain_graph=True)
    return torch.stack([x.square().sum() for x in gs]).sum().sqrt()


def run(k, name):
    t = time.time()
    unit()
    j = next(x for x in jobs() if x["seed"] == k and x["name"] == name)
    d = ROOT / j["run"]
    assert not (d / "done.json").exists()
    cache = ROOT / f"cache/{k}"
    meta = read(cache / "done.json")
    assert meta["lock"] == digest(ROOT / "lock.json") and meta["code"] == digest(
        SRC / "model.py"
    )
    assert digest(cache / "data.pt") == meta["sha"]
    rows = torch.load(cache / "data.pt", map_location="cuda", weights_only=True)
    m = center(k)
    torch.manual_seed(k)
    net = Selector(k, name).cuda()
    pair = name.endswith("Pair")
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    identity = dict(
        **j,
        initial=state_id(net),
        params=sum(p.numel() for p in net.parameters()),
        lock=meta["lock"],
        cache=meta["sha"],
        frozen=meta["frozen"],
        code={s: digest(SRC / s) for s in ["model.py", "train.py"]},
    )
    trace = []
    snap = {0: identity["initial"]}
    if (d / "resume.pt").exists():
        x = torch.load(d / "resume.pt", map_location="cpu", weights_only=True)
        assert x["identity"] == identity
        trace = x["trace"]
        snap = x["snap"]
        net.load_state_dict(x["net"])
        opt.load_state_dict(x["opt"])
    for i in range(len(trace), 1200):
        opt.zero_grad(set_to_none=True)
        p, c, ids = rows[i]
        kind = i % 5
        g = net(c)
        q = g.sigmoid()
        if i == 0:
            assert (q == 0.5).all()
        s = score(p, m, q, torch.ones_like(q, dtype=torch.bool))
        ix = pairs(kind, ids)
        l9 = objective(s, kind)
        cs = cross(s, kind, ix) if ix else torch.zeros_like(l9)
        direct = (l9 + cs) * 0.5 if ix else l9
        pref, stats = preference(p, g, kind)
        total = direct + pref if pair else direct
        gd = norm(direct, net)
        gp = norm(pref, net)
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        trace.append(
            [
                i + 1,
                kind,
                len(ix),
                len(ids) * 2,
                *torch.stack(
                    [l9, cs, direct, pref, total, gd, gp, grad, q.mean(), *stats]
                )
                .detach()
                .tolist(),
            ]
        )
        if i + 1 in (1, 600, 1200):
            snap[i + 1] = state_id(net)
            save(
                d / "resume.pt",
                dict(
                    identity=identity,
                    trace=trace,
                    snap=snap,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                ),
            )
    assert np.isfinite(trace).all() and all(
        int(v["step"]) == 1200 for v in opt.state.values()
    )
    assert snap[1200] != snap[0]
    save(d / "final.pt", net.state_dict())
    test = Selector(k, name).cuda()
    test.load_state_dict(torch.load(d / "final.pt", weights_only=True))
    with torch.no_grad():
        assert all(torch.equal(test(x), net(x)) for _, x, _ in rows[:5])
        slots = torch.cat(
            [net(x).sigmoid()[::3] for i, (_, x, _) in enumerate(rows) if i % 5 < 2]
        )
        assert len(slots) == 1920 and digest(cache / "data.pt") == meta["sha"]
    write(d / "trace.json", trace)
    write(
        d / "done.json",
        dict(
            **identity,
            sha=digest(d / "final.pt"),
            trace=digest(d / "trace.json"),
            snap=snap,
            completed=len(trace),
            mean=slots.double().mean().item(),
            sd=slots.double().std(unbiased=False).item(),
            start=t,
            seconds=time.time() - t,
            reload=True,
            device=os.getenv("CUDA_VISIBLE_DEVICES"),
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
