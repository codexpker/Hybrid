"""Independent FP32 runs. H0 sees task-matched cross-background pairs. H1 keeps V9's loss."""

import sys, os, time
import numpy as np
import torch
from torch.nn import functional as F
from ..tf_five.training import save
from ..tf_five.adapt import state_id
from ..tf_five.stream import objective
from ..tf_five.model import new_head
from .model import Gate, frozen, correction, load
from .plan import ROOT, SRC, digest, read, write, jobs


def pairs(kind, ids):
    if kind == 2:
        return []
    return [(i, j) for i, x in enumerate(ids) for j, y in enumerate(ids) if x != y]


def cross(h, kind, ix):
    z = h.reshape(-1, 3 if kind < 2 else 4)
    pos, neg = (z[:, 1:2], z[:, ::2]) if kind < 2 else (z[:, 2:], z[:, :2])
    i, j = zip(*ix)
    return F.softplus(neg[list(j), None, :] - pos[list(i), :, None]).mean((1, 2)).mean()


def base(row, a, c, v, s, gate):
    h = a[:, 0]
    live = v.any((1, 2))
    if row == "Fixed":
        return torch.where(live, s.fixed(a), h)
    if gate is None:
        return h
    return s.mix(a, gate(s.context(c, v), live))


def run(k, name):
    t = time.time()
    job = next(j for j in jobs() if j["seed"] == k and j["name"] == name)
    d = ROOT / job["run"]
    assert not (d / "done.json").exists()
    torch.manual_seed(k)
    row = name.split(".")[0]
    h0 = job["kind"] == "H0"
    source = ROOT / f"cache/{k}" / job["kind"]
    meta = read(source / "done.json")
    stamp = digest(ROOT / "lock.json")
    assert (
        meta["registration"] == stamp
        and meta["code"] == digest(SRC / "model.py")
        and digest(source / "data.pt") == meta["sha"]
    )
    data = torch.load(source / "data.pt", map_location="cuda", weights_only=True)
    scale = frozen(k)
    prior = None
    if h0:
        net = Gate(k, row).cuda()
    else:
        flag = name.split(".")[1]
        net = new_head(k).requires_grad_(True)
        if row in ("Adaptive", "Global"):
            prior = load(k, row, Gate(k, row))
        assert sum(p.numel() for p in net.parameters()) == 1121

    def identity():
        return [state_id(scale), state_id(prior) if prior else None, meta["frozen"]]

    refs = identity()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    init = state_id(net)
    manifest = dict(
        **job,
        code={n: digest(SRC / n) for n in ("model.py", "train.py")},
        registration=stamp,
        frozen=refs,
        cache=meta["sha"],
        source=meta["source"],
        initial=init,
        parameters=sum(p.numel() for p in net.parameters()),
    )

    def calc(net, i):
        a, f, v, c, ids = data[i]
        assert v.any(
            (1, 2)
        ).all()  # admission check in cache.py guarantees all planned windows are usable
        kind = i % 5
        if h0:
            w = net(scale.context(c, v), v.any((1, 2)))
            h = scale.mix(a, w)
            ix = pairs(kind, ids)
            l9 = objective(h, kind)
            extra = cross(h, kind, ix) if ix else l9.new_zeros(())
            reg = (w - 1).square().mean()
            loss = ((l9 + extra) * 0.5 if ix else l9) + 0.01 * reg
            diag = [
                len(ix),
                int(not ix and kind != 2),
                float(l9.detach()),
                float(extra.detach()),
                float(reg.detach()),
                *w.detach().mean(0).tolist(),
            ]
        else:
            h = base(row, a, c, v, scale, prior)
            delta, r = correction(net, flag, f, v, scale)
            h = h + delta
            loss = objective(h, kind)
            diag = [
                float(delta.detach().abs().mean()),
                float(r.detach().abs().mean()),
                float(((r.detach() / scale.b).tanh().abs() >= 0.95).float().mean()),
            ]
        return h, loss, diag

    with torch.no_grad():
        for i in range(5):
            a, _, v, c, _ = data[i]
            assert torch.equal(
                calc(net, i)[0], base(row, a, c, v, scale, prior) if not h0 else a[:, 0]
            )
    path = d / "resume.pt"
    trace = []
    snap = {"0": init}
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["config"] == manifest
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        trace = ck["trace"]
        snap = ck["snap"]
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda"])
    for i in range(len(trace), 1200):
        opt.zero_grad(set_to_none=True)
        h, loss, diag = calc(net, i)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        if i == 1 and name == "Adaptive":
            assert net.hidden.weight.grad.norm() > 0
        opt.step()
        trace.append([i + 1, i % 5, float(loss.detach()), float(g), *diag])
        if i + 1 in (1, 600, 1200):
            snap[str(i + 1)] = state_id(net)
            assert identity() == refs
        if (i + 1) % 200 == 0:
            save(
                path,
                dict(
                    config=manifest,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    trace=trace,
                    snap=snap,
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                ),
            )
            print(i + 1, time.time() - t, flush=True)
    assert np.isfinite(trace).all() and all(
        int(v["step"]) == 1200 for v in opt.state.values()
    )
    assert state_id(net) != init
    save(d / "final.pt", net.state_dict())
    clone = Gate(k, row).cuda() if h0 else new_head(k)
    clone.load_state_dict(torch.load(d / "final.pt", weights_only=True))
    with torch.no_grad():
        assert all(torch.equal(calc(clone, i)[0], calc(net, i)[0]) for i in range(5))
        mean = None
        if name == "Adaptive":
            w = torch.cat(
                [
                    net(scale.context(c, v), v.any((1, 2)))[::3]
                    for i, (_, _, v, c, _) in enumerate(data)
                    if i % 5 < 2
                ]
            )
            assert len(w) == 1920
            mean = w.double().mean(0).float().tolist()
    write(d / "trace.json", trace)
    write(
        d / "done.json",
        dict(
            **manifest,
            sha=digest(d / "final.pt"),
            state=state_id(net),
            trace=digest(d / "trace.json"),
            snap=snap,
            start=t,
            seconds=time.time() - t,
            completed=len(trace),
            mean=mean,
            peak=torch.cuda.max_memory_allocated(),
            device=os.environ.get("CUDA_VISIBLE_DEVICES"),
            reload=True,
        ),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
