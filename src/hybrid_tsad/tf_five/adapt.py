"""Independent graph-only updates, calibrated once on matched source slots per parent."""

import hashlib, sys, time
import numpy as np
import torch
from ..lag_masked.data import Source
from ..tf_pool.inference import Endpoint
from .training import Run, grad, jbatch, captured, auditpair, make_id
from .model import Detector, signature
from .relation import check_views, relation
from .slots import Slots
from .stream import make
from .plan import ROOT, SRC, write, read, digest, manifest, sha


def replay(i):
    return make(Source().groups["fit"], 91219031, i)[0]


def auxiliary(net, params, slots, i, cache):
    terms = []
    for n, b in slots.batches(i):

        def run(x, w):
            per, diag = relation(net, x)
            value = (per * w).sum() / 16
            return value.detach(), grad(value, params), diag

        mask = (torch.arange(len(b), device=b.device) < n).float()
        loss, g, summary = captured(cache, ("L", tuple(b.shape)), run, b, mask)
        terms.append((loss, g, summary[:n]))
    return (
        sum(t[0] for t in terms),
        sum(t[1] for t in terms),
        torch.cat([t[2] for t in terms]),
    )


def source_score(net, params, i, cache):
    x = replay(i)
    j, h = jbatch(net, params, torch.from_numpy(x).cuda(), i % 5, cache)
    return j, h, x


def state_id(m):
    return sha(
        b"".join(
            k.encode() + v.detach().contiguous().cpu().numpy().tobytes()
            for k, v in m.state_dict().items()
        )
    )


def graph_check(net, b):
    with torch.no_grad():
        q, diag, A, mu, _, _, _ = relation(net, b, details=True)
        mass = A.unflatten(2, (-1, 7)).sum(2)
        return A, dict(
            graph=make_id(A),
            positive=float(mass[:, :, 1:].sum(2).mean()),
            zero=float(mass[:, :, 0].mean()),
            mu=make_id(mu),
            e=diag[:, :3].mean(0).tolist(),
            coverage=diag[:, 5:].mean(0).tolist(),
            rel=float(q.mean()),
        )


def probe(key):
    t = time.time()
    _, parent, seed = key.split("/")
    k = int(seed)
    d = ROOT / key
    d.mkdir(parents=True, exist_ok=True)
    net = Detector(k, parent)
    params = net.allow("graph")
    start = state_id(net)
    views = check_views(net, params)
    x = torch.from_numpy(replay(3)).cuda()
    graph, stat = graph_check(net, x)
    control = Detector(k, {"B": "A", "D": "C"}.get(parent, parent))
    assert state_id(control.reader) == state_id(net.reader)
    with torch.no_grad():
        z = net(x)
        torch.testing.assert_close(control(x), net(x, off=True), atol=0, rtol=0)
        torch.testing.assert_close(z, Detector(k, parent)(x), atol=0, rtol=0)
        if parent == "Z0":
            torch.testing.assert_close(z, Endpoint(k)(x), atol=0, rtol=0)
    slots = Slots("S")
    cache = {}
    pairs = []
    gradients = []
    for i in range(20):
        j, h, _ = source_score(net, params, i, cache)
        q, g, diag = auxiliary(net, params, slots, i, cache)
        pairs.append([i % 5, *auditpair(h, g), float(j), float(q)])
        gradients.append(g.cpu())
    a = np.array(pairs)[:, 1:3]
    assert np.isfinite(a).all() and (a.max(0) > 0).all()
    med = np.median(a, 0)
    fallback = med.min() == 0
    if fallback:
        med = [np.median(col[col > 0]) for col in a.T]
    ratio = float(med[0] / max(med[1], 1e-12))
    assert state_id(net) == start
    torch.save(torch.stack(gradients), d / "probe.pt")
    torch.save(
        dict(
            A=graph.cpu(),
            score=z.cpu(),
            off=control(x).detach().cpu(),
            mu=relation(net, x, details=True)[3].detach().cpu(),
        ),
        d / "base.pt",
    )
    write(
        d / "done.json",
        dict(
            run=key,
            parent=parent,
            seed=k,
            eta=ratio,
            probes=pairs,
            fallback=bool(fallback),
            init=start,
            head=state_id(net.head) if net.head else None,
            reader=state_id(net.reader),
            value=state_id(net.reader.value),
            graph=stat,
            views=views,
            coeff=net.w.tolist(),
            gamma=net.gamma.item(),
            bias=net.m.tf.bias.item(),
            identity=net.identity(),
            locked=digest(ROOT / "lock.json"),
            elapsed=time.time() - t,
            gradient=digest(d / "probe.pt"),
            scores=digest(d / "base.pt"),
        ),
    )
    print("eta", ratio, "seconds", time.time() - t)


def train(job):
    run = Run(job)
    k = run.k
    p = job["parent"]
    arm = job["arm"]
    probe = read(ROOT / "parents.json")[f"{p}/{k}/Z"]
    slots = Slots(arm)
    net = Detector(k, p)
    assert state_id(net) == probe["init"] and probe["locked"] == run.record["lock"]
    initial = {k: v.detach().clone() for k, v in net.reader.state_dict().items()}
    run.anchor = torch.from_numpy(replay(3)).cuda()
    prior = signature(net, run.anchor)
    eta = probe["eta"]
    hsh = hashlib.sha256()
    params = net.allow("graph")
    run.record["files"].update(
        {name: digest(SRC / name) for name in ("adapt.py", "slots.py", "relation.py")}
    )
    run.setup(
        net,
        "graph",
        3e-5,
        dict(
            parent_sha=probe["init"],
            ratio=eta,
            source=run.lock["streams"]["91219031"]["sha"],
            auxiliary=slots.info["positions"],
            slots=slots.info["groups"],
            probe=probe["gradient"],
        ),
    )
    assert run.record["identity"] == probe["identity"]
    cache = {}
    anchor = run.anchor
    ref = Detector(k, p)
    a0, stat = graph_check(ref, anchor)
    assert stat["graph"] == probe["graph"]["graph"]

    def inspect(step):
        a, s = graph_check(net, anchor)
        run.record["snapshots"][str(step)].update(
            graph=s,
            change=float((a - a0).abs().mean()),
            maximum=float((a - a0).abs().max()),
        )
        if step:
            assert (a - a0).abs().max() > 0

    if not run.cursor:
        inspect(0)
    records = []
    for i in range(2000):
        if i < run.cursor:
            hsh.update(replay(i).tobytes())
            continue
        j, h, x = source_score(net, params, i, cache)
        hsh.update(x.tobytes())
        q, g, diag = auxiliary(net, params, slots, i, cache)
        details = [i % 5, float(j), float(q), *auditpair(h, g), *diag.mean(0).tolist()]
        run.step(i, j + eta * q, h + eta * g, details)
        if i + 1 in (1, 1000, 2000):
            inspect(i + 1)
        if arm == "SMD-U":
            records.append(diag.cpu().numpy())
            if (i + 1) % 250 == 0:
                np.save(run.path / f"coverage_{i + 1}.npy", np.stack(records))
                records.clear()
    assert hsh.hexdigest() == run.record["source"]
    assert np.mean(np.array(run.trace)[:, 7] > 0) > 0
    if arm == "SMD-U":
        cv = np.concatenate(
            [np.load(run.path / f"coverage_{j}.npy") for j in range(250, 2001, 250)]
        )
        assert cv.shape[:2] == (2000, 16)
        run.record["per_device"] = {
            str(i): cv.reshape(32000, -1)[slots.group == i].mean(0).tolist()
            for i in range(28)
        }
    after = signature(net, anchor)
    for x, y in zip(prior[:-1], after[:-1]):
        assert torch.equal(x, y)
    trained = {k: v.detach().clone() for k, v in net.reader.state_dict().items()}
    net.reader.load_state_dict(initial)
    assert torch.equal(net(anchor), prior[-1])
    net.reader.load_state_dict(trained)
    run.record["reset"] = make_id(prior[-1])
    run.record["unchanged"] = [make_id(v) for v in after[:-1]]
    run.finish()


if __name__ == "__main__":
    name = sys.argv[1]
    if name.startswith("probe/"):
        probe(name)
    else:
        train(next(j for j in manifest()["v10"] if j["run"] == name))
