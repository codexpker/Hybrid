"""Share the frozen backbone for four score arrays. No target labels."""

import time
import sys
import torch
import numpy as np
from ..conditional_response.campaign import wait
from ..conditional_local_events.score import entries, bounds, write, digest
from ..conditional_response.diagnostics import local
from .outgoing import pooled
from .train import ROOT, load
from .diagnostics import run

NEW = ("H", "F", "F-ref")
COLUMNS = ["TF", *NEW, "zero", "positive", "ok", "due", "used", "valid_edges"]


def fused(net, h, f, x):
    cache = []
    o, r = net._run(x, x.isfinite(), diagnostic=True, capture=cache)
    gh = pooled(r, "H")[0]
    gf, z, p, due, k, w = pooled(r, "F")

    def score(pr, g):
        delta = pr.project(g)
        e = torch.stack(
            [net.compare_tail(t + delta[:, :, i]) for i, t in enumerate(cache)], 2
        )
        return net.classify(torch.cat([e, o["e"][..., -4:]], -1))[1]

    idx = local(o).argmax(dim=1, keepdim=True)

    def dominant(a):
        return a.any(2).gather(1, idx).squeeze(1)

    cols = [
        o["system"],
        score(h, gh),
        score(f, gf),
        score(f, gh),
        dominant(z),
        dominant(p),
        r.ok.sum(1),
        (due * r.ok[..., None]).sum((1, 2)),
        (k * r.ok[..., None]).sum((1, 2)),
        (w > 0).sum((1, 2)),
    ]
    return torch.stack(cols, -1)


class Shared:
    def __init__(self, models, c):
        net, h, f = models
        self.batch = 2048 // c
        self.x = torch.randn(self.batch, c, 192, device="cuda")

        def forward():
            return fused(net, h, f, self.x)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                ref = forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = forward()
        self.graph.replay()
        torch.testing.assert_close(self.out, ref)

    def __call__(self, a):
        self.x[: len(a)].copy_(a.mT)
        self.graph.replay()
        return self.out[: len(a)].clone()


@torch.no_grad()
def public(lane):
    dest = ROOT / f"lane{lane}"
    if (dest / "done.json").exists():
        return
    start = time.monotonic()
    dest.mkdir(exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    nets = [load(m) for m in ("TF", *NEW)]
    models = nets[0], nets[1].outgoing, nets[2].outgoing
    prev = None
    records = []
    for task, get, panels, identity in entries("Z"):
        a, b = bounds(*panels["public"], lane)
        c = get(np.array([a])).shape[-1]
        if c != prev:
            score = Shared(models, c)
            prev = c
            x = get(np.arange(a, min(a + score.batch, b)))
            ref = score(x)
            for i, net in enumerate(nets):
                q = net(x.mT.contiguous(), x.mT.contiguous().isfinite())["system"]
                torch.testing.assert_close(ref[:, i], q, atol=0.002, rtol=2e-5)
        z = (
            torch.cat(
                [
                    score(get(np.arange(i, min(i + score.batch, b))))
                    for i in range(a, b, score.batch)
                ]
            )
            .cpu()
            .numpy()
        )
        assert z.shape == (b - a, len(COLUMNS)) and np.isfinite(z).all()
        path = dest / (task + ".npy")
        np.save(path, z)
        records.append(
            dict(task=task, start=a, end=b, identity=identity, sha=digest(path))
        )
        print(task, a, b, time.monotonic() - start)
    assert len(records) == 67
    write(
        dest / "done.json",
        dict(
            records=records,
            columns=COLUMNS,
            models={m: digest(ROOT / m / "Z.pt") for m in ("H", "F")},
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("sealed", lane)


if __name__ == "__main__":
    torch.set_num_threads(1)
    lane = int(sys.argv[1])
    assert lane in range(4)
    for m in ("H", "F"):
        wait(ROOT / m / "Z.json")
    if lane != 2:
        run({0: "H", 1: "F", 3: "F-ref"}[lane])
    public(lane)
