"""Two domains per update. Capture microbatch forward/backward, never optimizer state."""

import hashlib
import sys
import time
import torch
import numpy as np
import pandas as pd
from ..lag_masked.data import Source, digest, write
from ..lag_masked.preserved_own_read import training as previous
from .model import Model, ROOT, CFG, read, code, SCALES, EXTRA, raw_inputs


def schedule(key):
    if key == "A-MS":
        src = Source()
        plan, sha = src.schedule(2025, "warm", 2000, 8)
        assert sha == CFG["warm"]
    else:
        src, plan = previous.source(2025)
        assert src.schedule(2025, "adapt", 2000, 8)[1] == CFG["adapt"]
    return src, plan


def draw(src, plan, i, d):
    ids, ends = [plan[f"{k}{d}"][i] for k in ("id", "end")]
    assert len(ids) == 8 and min(ends) >= 191
    return torch.from_numpy(src.windows(d, ids, ends)).cuda().mT.contiguous()


def scales(k):
    return EXTRA if k == "A-MS" else SCALES if k == "AR-MS" else (16,)


def losses(model, key, raw):
    x, v, s, clean, m = raw_inputs(raw, raw.isfinite())
    tf = model.tf
    parts = []
    if key != "A-MS":
        r = model.readers[key]
        graph = tf.graph(x, v, reader=r)
    for n in scales(key):
        if key == "A-MS":
            valid = v[..., -n:]
            err = model.own(clean, v, n) - clean[..., -n:]
            parts.append((err.square() * valid).sum())
        else:
            repl = None if key == "R16" else model.own(clean, v, n)
            _, mu, z = tf.scale(
                x,
                v,
                *graph,
                n,
                clean,
                m,
                s,
                replacement=repl,
                reader=r,
                predict_only=True,
            )
            y = x[..., -n:]
            inv = torch.fft.irfft(
                torch.view_as_complex(z.contiguous()), n=n, norm="ortho"
            )
            per = (
                ((y - mu) * s).square().mean(-1)
                + 0.1 * ((tf.transform(y) - z) * s[..., None]).abs().mean((-1, -2))
                + 0.1 * ((inv - mu) * s).abs().mean(-1)
            )
            parts.append((per * v[..., -n:].all(-1)).sum())
    return torch.stack(parts)


def denom(key, b):
    valid = b.isfinite()
    dims = [valid[..., -n:] for n in scales(key)]
    return (
        torch.stack([(v if key == "A-MS" else v.all(-1)).sum() for v in dims])
        .float()
        .clamp_min(1)
    )


class Micro:
    def __init__(self, model, key, b):
        self.key = key
        self.x = b[:4].clone()
        self.div = denom(key, b)

        def run():
            vals = losses(model, key, self.x) / self.div
            (0.5 * vals.mean()).backward()
            return vals.detach()

        params = list(model.target(key).parameters())
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                for p in params:
                    if p.grad is not None:
                        p.grad.zero_()
                ref = run()
            grads = vector(params, True)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = run()
        for p in params:
            p.grad.zero_()
        self.graph.replay()
        torch.testing.assert_close(ref, self.out)
        torch.testing.assert_close(grads, vector(params, True), atol=2e-5, rtol=2e-5)

    def __call__(self, b):
        self.div.copy_(denom(self.key, b))
        total = torch.zeros_like(self.out)
        for micro in b.split(4):
            self.x.copy_(micro)
            self.graph.replay()
            total += self.out
        return total


def vector(params, grad=False):
    return torch.cat([(p.grad if grad else p.detach()).flatten() for p in params])


def frozen(model):
    h = hashlib.sha256()
    for k, t in [*model.named_parameters(), *model.named_buffers()]:
        if not t.requires_grad:
            h.update(k.encode() + t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def permissions(m, key):
    assert not any(a.training for a in m.modules())
    params = list(m.target(key).parameters())
    assert set(params) == {p for p in m.parameters() if p.requires_grad}
    assert vector(params).numel() == (2076 if key == "A-MS" else 18073)
    return {k: list(p.shape) for k, p in m.named_parameters() if p.requires_grad}


def diagnostics(m, key, b):
    params = list(m.target(key).parameters())
    vals = losses(m, key, b[:4]) / denom(key, b[:4])
    grad = [
        torch.cat(
            [t.flatten() for t in torch.autograd.grad(v, params, retain_graph=True)]
        )
        .norm()
        .item()
        for v in vals.unbind()
    ]
    assert all(np.isfinite(grad)) and min(grad) > 0
    return dict(
        frozen=frozen(m),
        allowed=permissions(m, key),
        loss=vals.detach().tolist(),
        gradient=grad,
    )


def train(key):
    start = time.monotonic()
    check = read(ROOT / "plan.json")
    assert check["config"] == CFG and check["code"] == code()
    d = ROOT / key
    d.mkdir(exist_ok=True)
    assert not (d / "final.pt").exists()
    src, plan = schedule(key)
    m = Model([key], training=key)
    anchor = draw(src, plan, 0, 0)
    if key == "AR-MS":
        from .checks import isolation

        with torch.no_grad():
            parent = Model(["A-MS"])
            assert torch.equal(m(anchor), parent(anchor))
            isolation(m, anchor)
    params = list(m.target(key).parameters())
    opt = torch.optim.AdamW(params, lr=CFG["lr"], weight_decay=CFG["wd"])
    assert set(opt.param_groups[0]["params"]) == set(params)
    init = vector(params)
    audit = {"0": dict(**diagnostics(m, key, anchor), update=0.0)}
    workers = [Micro(m, key, draw(src, plan, 0, j)) for j in range(2)]
    trace = []
    complete = 0
    for i in range(2000):
        opt.zero_grad(set_to_none=False)
        batches = [draw(src, plan, i, j) for j in range(2)]
        vals = torch.stack([w(b) for w, b in zip(workers, batches)])
        complete += int(sum(b.isfinite().all((1, 2)).sum() for b in batches))
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        trace.append([i + 1, norm.item(), *vals.flatten().tolist()])
        if i + 1 in (1, 1000, 2000):
            probe = diagnostics(m, key, anchor)
            assert probe["frozen"] == audit["0"]["frozen"]
            audit[str(i + 1)] = dict(
                **probe, update=(vector(params) - init).norm().item()
            )
        if not i or (i + 1) % 100 == 0:
            print(key, i + 1, vals.mean().item(), norm.item(), time.monotonic() - start)
    pd.DataFrame(
        trace,
        columns=["step", "norm"]
        + [f"{name}_{n}" for name in ["TEP", "HAI"] for n in scales(key)],
    ).to_csv(d / "trace.csv", index=False)
    path = d / "final.pt"
    torch.save(m.target(key).state_dict(), path)
    seconds = time.monotonic() - start
    write(
        d / "final.json",
        dict(
            key=key,
            config=digest(ROOT / "plan.json"),
            sha=digest(path),
            audit=audit,
            init=hashlib.sha256(init.cpu().numpy().tobytes()).hexdigest(),
            complete=complete,
            windows=32000,
            scales=scales(key),
            seconds=seconds,
            windows_per_sec=32000 / seconds,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("sealed", key, digest(path))


if __name__ == "__main__":
    torch.set_num_threads(1)
    train(sys.argv[1])
    if sys.argv[1] == "A-MS":
        train("AR-MS")
