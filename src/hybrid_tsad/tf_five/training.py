"""Graph-captured microbatches. The optimizer and checkpoint cursor stay outside capture."""

import time, os, sys, hashlib
import torch
import numpy as np
from torch.nn import functional as F
from ..tf_multiscale.model import raw_inputs
from ..tf_multiscale.train import draw, vector
from .model import Detector, new_head, signature
from .stream import make, objective, normal_plan
from .plan import ROOT, SRC, digest, sha, read, write, manifest

NS = (4, 8, 16)


def prediction(model, raw, div):
    x, v, s, clean, m = raw_inputs(raw, raw.isfinite())
    tf = model.tf
    r = model.readers["AR-MS"]
    graph = tf.graph(x, v, reader=r)
    parts = []
    for n in NS:
        _, mu, z = tf.scale(
            x,
            v,
            *graph,
            n,
            clean,
            m,
            s,
            replacement=model.own(clean, v, n),
            reader=r,
            predict_only=True,
        )
        y = x[..., -n:]
        inv = torch.fft.irfft(torch.view_as_complex(z.contiguous()), n=n, norm="ortho")
        per = (
            ((y - mu) * s).square().mean(-1)
            + 0.1 * ((tf.transform(y) - z) * s[..., None]).abs().mean((-1, -2))
            + 0.1 * ((inv - mu) * s).abs().mean(-1)
        )
        parts.append((per * v[..., -n:].all(-1)).sum())
    return (torch.stack(parts) / div).mean() * 0.5


def grad(loss, params):
    return torch.cat([p.reshape(-1) for p in torch.autograd.grad(loss, params)])


def install(params, g):
    for p, t in zip(params, g.split([p.numel() for p in params])):
        p.grad = t.view_as(p)


class Graph:
    def __init__(self, fun, *inputs):
        self.x = [x.clone() for x in inputs]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                ref = fun(*self.x)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = fun(*self.x)
        self.graph.replay()
        torch.testing.assert_close(self.out, ref, atol=3e-5, rtol=3e-5, equal_nan=False)

    def __call__(self, *args):
        for x, y in zip(self.x, args, strict=True):
            x.copy_(y)
        self.graph.replay()
        return tuple(t.detach().clone() for t in self.out)


def captured(cache, key, fn, *xs):
    if key not in cache:
        cache[key] = Graph(fn, *xs)
    return cache[key](*xs)


def jbatch(net, params, x, kind, cache, back=True):
    def run(a):
        with torch.set_grad_enabled(back):
            j = objective(net(a), kind)
            return j.detach(), grad(j, params) if back else a.new_zeros(())

    return captured(cache, ("J", kind, x.shape[1], back), run, x)


def pbatch(net, params, batches, cache):
    def run(a, d):
        p = prediction(net.m, a, d)
        return p.detach(), grad(p, params)

    parts = []
    for x in batches:
        div = (
            torch.stack([x[..., -n:].isfinite().all(-1).sum() for n in NS])
            .float()
            .clamp_min(1)
        )
        for a in x.split(4):
            parts.append(captured(cache, ("P", x.shape[1]), run, a, div))
    return tuple(sum(z) for z in zip(*parts))


def auditpair(g, h):
    return [g.norm().item(), h.norm().item(), F.cosine_similarity(g, h, dim=0).item()]


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def make_id(t):
    return sha(t.detach().cpu().contiguous().numpy().tobytes())


class Run:
    def __init__(self, job):
        self.start = time.time()
        self.job = job
        self.path = ROOT / job["run"]
        self.path.mkdir(parents=True, exist_ok=True)
        assert not (self.path / "done.json").exists()
        self.k = job["seed"]
        torch.manual_seed(self.k)
        self.lock = read(ROOT / "lock.json")
        assert self.lock["plan"] == manifest() == read(SRC / "plan.json")
        self.record = dict(
            **job,
            started=self.start,
            lock=digest(ROOT / "lock.json"),
            device=os.getenv("CUDA_VISIBLE_DEVICES"),
            files={
                k: digest(SRC / k)
                for k in ["training.py", "plan.py", "model.py", "stream.py"]
            },
        )
        self.trace = []
        self.cursor = 0

    def setup(self, net, stage, lr, extra):
        self.net = net
        self.module = net.head if stage == "head" else net.reader
        self.params = net.allow(stage)
        self.init = vector(self.params)
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=1e-4)
        self.record.update(
            extra, identity=net.identity(), initial=make_id(self.init), snapshots={}
        )
        self.check(0)
        print(self.job, self.record["identity"], extra.get("ratio"), flush=True)
        path = self.path / "resume.pt"
        if path.exists():
            t = torch.load(path, map_location="cpu", weights_only=True)
            for k in (
                "run",
                "initial",
                "lock",
                "identity",
                "files",
                "source",
                "auxiliary",
            ):
                assert self.record.get(k) == t["record"].get(k), k
            self.module.load_state_dict(t["state"])
            self.opt.load_state_dict(t["optimizer"])
            self.trace = t["trace"]
            self.cursor = t["step"]
            self.record = t["record"]
            assert self.cursor == len(self.trace)
            torch.set_rng_state(t["rng"])
            torch.cuda.set_rng_state(t["cuda"])
            print("resume", self.cursor)

    def check(self, i):
        assert self.net.identity() == self.record["identity"]
        v = vector(self.params)
        self.record["snapshots"][str(i)] = dict(
            norm=float((v - self.init).norm()),
            weight=make_id(v),
            frozen=self.record["identity"]["frozen"],
        )

    def step(self, i, loss, g, details):
        assert i == len(self.trace)
        install(self.params, g)
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.opt.step()
        n = i + 1
        self.trace.append([n, float(loss), float(norm), *details])
        if n in (1, 1000, self.job["steps"]):
            self.check(n)
        if n % 100 == 0 or n == 1:
            print(n, self.trace[-1], round(time.time() - self.start, 2), flush=True)
        if n % 250 == 0 or n == self.job["steps"]:
            save(
                self.path / "resume.pt",
                dict(
                    step=n,
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                    optimizer=self.opt.state_dict(),
                    state=self.module.state_dict(),
                    trace=self.trace,
                    record=self.record,
                ),
            )

    def finish(self):
        n = len(self.trace)
        assert n == self.job["steps"] and all(
            int(t["step"].item()) == n for t in self.opt.state.values()
        )
        assert (
            np.isfinite(self.trace).all()
            and self.record["snapshots"][str(n)]["norm"] > 0
        )
        p = self.path / "final.pt"
        save(p, self.module.state_dict())
        b = self.anchor
        with torch.no_grad():
            before = self.net(b)
            phase = self.job.get("phase", "")
            parent = (
                "Z0"
                if phase.startswith("R")
                else ("A" if phase == "H1_R0" else "C")
                if phase
                else self.job["parent"]
            )
            other = Detector(self.k, parent)
            if phase.startswith("H"):
                other.head = new_head(self.k)
            target = other.head if phase.startswith("H") else other.reader
            target.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
            after = other(b)
            torch.testing.assert_close(before, after, rtol=0, atol=0)
            if phase.startswith("H"):
                assert torch.equal(other(b, off=True), Detector(self.k, parent)(b))
        write(self.path / "trace.json", self.trace)
        self.record.update(
            sha=digest(p),
            trace=digest(self.path / "trace.json"),
            completed=n,
            seconds=time.time() - self.start,
            peak=torch.cuda.max_memory_allocated(),
            reloaded=make_id(after),
            finished=time.time(),
        )
        write(self.path / "done.json", self.record)
        print("done", self.job["run"], self.record["seconds"])


def reader(job):
    run = Run(job)
    k = run.k
    src, plan, ph = normal_plan(k)
    net = Detector(k)
    params = net.allow("reader")
    anchor = run.anchor = draw(src, plan, 0, 0)[:4]
    cache = {}
    back = job["phase"] == "R1"

    def batch(i, enable):
        normal = [draw(src, plan, i, d) for d in range(2)]
        x = make(src.groups["fit"], 91219001, i)[0]
        p, g = pbatch(net, params, normal, cache)
        j, h = jbatch(net, params, torch.from_numpy(x).cuda(), i % 5, cache, enable)
        return p, g, j, h, x

    prior = signature(net, anchor)
    probes = []
    for i in range(20):
        p, g, j, h, _ = batch(i, True)
        probes.append([i % 5, *auditpair(g, h)])
    a, b = np.median(probes, axis=0)[1:3]
    assert min(a, b) > 0 and np.isfinite(probes).all()
    ratio = float(a / max(b, 1e-12))
    if not back:
        for key in list(cache):
            if key[0] == "J":
                del cache[key]
    stream = run.lock["streams"]["91219001"]["sha"]
    run.setup(
        net,
        "reader",
        1e-4,
        dict(source=stream, auxiliary=ph, probes=probes, ratio=ratio, backward_J=back),
    )
    hsh = hashlib.sha256()
    for i in range(2000):
        if i < run.cursor:
            hsh.update(make(src.groups["fit"], 91219001, i)[0].tobytes())
            continue
        p, g, j, h, x = batch(i, back)
        hsh.update(x.tobytes())
        info = auditpair(g, h) if back else [g.norm().item(), 0.0, 0.0]
        run.step(
            i,
            p + ratio * j if back else p,
            g + ratio * h if back else g,
            [i % 5, float(p), float(j), *info],
        )
    assert hsh.hexdigest() == stream
    after = signature(net, anchor)
    for x, y in zip(prior[:-1], after[:-1]):
        assert torch.equal(x, y)
    run.record["unchanged"] = [make_id(v) for v in after[:-1]]
    run.finish()


def head(job):
    from .stream import stream

    run = Run(job)
    k = run.k
    parent = "A" if job["phase"] == "H1_R0" else "C"
    net = Detector(k, parent)
    frozen_data = []
    cache = {}

    @torch.no_grad()
    def process(i, x):
        b = torch.from_numpy(x).cuda()
        if not i:
            run.anchor = b[:4].clone()
        frozen_data.append(
            captured(cache, tuple(b.shape), lambda a: net(a, cache=True), b)
        )

    doc, _ = stream(91219002, 1200, process)
    assert doc == run.lock["streams"]["91219002"]
    cache.clear()
    net.head = new_head(k)
    base, f, v = frozen_data[0]
    assert torch.equal(base, base + net.head(f, v))
    run.setup(
        net,
        "head",
        1e-3,
        dict(
            source=doc["sha"],
            reader=digest(ROOT / job["init"] / "final.pt"),
            cache_seconds=time.time() - run.start,
        ),
    )
    for i in range(run.cursor, 1200):
        h, f, v = frozen_data[i]
        loss = objective(h + net.head(f, v), i % 5)
        g = grad(loss, run.params)
        if i == 1:
            assert g[:1056].norm() > 0
        run.step(i, loss.detach(), g, [i % 5])
    run.finish()


if __name__ == "__main__":
    j = next(j for j in manifest()["v9"] if j["run"] == sys.argv[1])
    (reader if j["phase"].startswith("R") else head)(j)
