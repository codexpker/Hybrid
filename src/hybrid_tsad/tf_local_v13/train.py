"""One matched trajectory. Bounded per-position correction with optional margin preservation."""

import os
import sys
import time

import numpy as np
import torch

from ..tf_adaptive.train import cross, pairs
from ..tf_five.adapt import state_id
from ..tf_five.stream import objective
from ..tf_five.training import save
from .model import Local, reduce
from .plan import ROOT, SRC, R, cfg, digest, jobs, read, write

PREF = cfg()["pref"]
TRACE = "step kind cross_pairs n L9 Lcross direct keep total grad_direct grad_keep grad_total eligible active bound_rate lower saturation tiny1e6 tiny1e4 tiny1e2 delta_abs".split()


def shortfall(k, g, r, b):
    return (k > 0).float() * (k - g).relu() / (2 * b), (k - r - 2 * b).relu() / (2 * b)


def unit():
    x = torch.tensor([0.0, -1.0, 1.0, 3.0])
    m = torch.tensor([-1.0, -2.0, 2.0, 1.0], requires_grad=True)
    v, lower = shortfall(x, m, x * 0, 1.0)
    assert v.tolist() == [0, 0, 0, 1] and lower.sum() == 0.5
    v.mean().backward()
    assert m.grad.tolist() == [0, 0, 0, -0.125]


def calc(net, row, kind, b, aligned, ix):
    p, f, v, h, l, _ = row
    d = net(f, v, b)
    delta = reduce(p, d, v, aligned)
    s = h + delta
    l9 = objective(s, kind)
    cs = cross(s, kind, ix) if ix else l9.new_zeros(())
    direct = (l9 + cs) * 0.5 if ix else l9
    a, n = PREF[kind]

    def gap(z):
        x = z.view(-1, 3 if kind < 3 else 4)
        return x[:, a] - x[:, n]

    r = gap(h)
    k = r if kind < 2 else gap(l)
    loss, lb = shortfall(k, gap(s), r, b)
    support = (f[..., 11] > 0) & v
    sat = ((d.abs() >= b * 0.99) & support).sum() / support.sum().clamp_min(1)
    return torch.stack(
        [
            l9,
            cs,
            direct,
            loss.mean(1).mean(),
            (k > 0).float().mean(),
            (loss > 0).float().mean(),
            (lb > 0).float().mean(),
            lb.mean(),
            sat,
            *[((k > 0) & (k <= t)).float().mean() for t in [1e-6, 1e-4, 0.01]],
            delta.abs().mean(),
        ]
    )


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
    b = torch.tensor(meta["b"], device="cuda")
    torch.manual_seed(k)
    net = Local(k).cuda()
    assert state_id(net) == read(ROOT / "lock.json")["assets"][str(k)]["initial"]
    aligned = name.startswith("Aligned")
    keep = name.endswith("Keep") or name == R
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
        ids, first, second = rows[i]
        kind = i % 5
        ix = pairs(kind, ids)
        vals = calc(net, first, kind, b, aligned, ix)
        if second is not None:
            vals = (
                vals + calc(net, first if name == R else second, kind, b, aligned, ix)
            ) * 0.5
        direct, pref = vals[2], vals[3]
        total = direct + pref if keep else direct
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
                len(ix) * (1 + (kind < 2)),
                len(ids) * 2 * (1 + (kind < 2)),
                *torch.cat([vals[:4], torch.stack([total, gd, gp, grad]), vals[4:]])
                .detach()
                .cpu()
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
    test = Local(k).cuda()
    test.load_state_dict(torch.load(d / "final.pt", weights_only=True))
    with torch.no_grad():
        normal = []
        for i, (_, first, _) in enumerate(rows):
            p, f, v, h, *_ = first
            if i < 5:
                assert torch.equal(test(f, v, b), net(f, v, b))
            if i % 5 < 2:
                normal.append((h + reduce(p, net(f, v, b), v, aligned))[::3])
        slots = torch.cat(normal)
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
            median=float(np.median(slots.cpu().numpy().astype(float))),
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
