"""Parallel contiguous slices. The only public inputs here are numeric windows."""

import time
import sys
import numpy as np
import torch
from ..conditional_response.campaign import wait
from ..conditional_local_events.score import entries, bounds, digest, write
from .model import Model, ROOT, STATES, read
from .scores import Scores, diagnostic, TF
from .readout import Replay


class Inference:
    def __init__(self, net):
        self.net = net
        self.engine = Scores(net.tf.bias, read(ROOT / "frozen.json")["coeff"])
        self.names = []
        self.net.own.register_forward_hook(self.remember)

    def remember(self, module, args, out):
        if args[2] == 16:
            self.old = out

    def __call__(self, x):
        z, rows, _, s = self.net(x, detail=True)
        values = self.engine(z)
        values.update(diagnostic(z, self.net.tf.bias))
        v = x.isfinite()
        values["oldOwn"] = (
            (self.old[..., -1] - x[..., -1].masked_fill(~v[..., -1], 0))
            .abs()
            .masked_fill(~v[..., -1], 0)
            .mean(1)
        )
        small = s <= 0.050001
        values["incomplete"] = (~v.all((1, 2))).float()
        values["small"] = small.float().sum((1, 2))
        for j, n in enumerate((4, 8, 16, 32)):
            for i, k in [(1, "own"), (2, "joint")]:
                pred = rows["AR-MS"][j][i]
                values[f"small_{k}{n}"] = pred.abs().masked_fill(~small, 0).amax((1, 2))
        self.names = list(values)
        return torch.stack(list(values.values()), 1)


def pieces():
    for task, get, panels, identity in entries("Z"):
        c = get(np.array([panels["public"][0]])).size(-1)
        bs = 2048 // c
        # Preserve parent shard boundaries and whole original prediction batches.
        for lane in range(4):
            a, b = bounds(*panels["public"], lane)
            size = bs * max(1, 8192 // bs)
            for i in range(a, b, size):
                yield task, get, identity, c, bs, i, min(i + size, b)


def folder(task, i):
    return ROOT / "segments" / (task + "_" + str(i))


@torch.no_grad()
def worker(device):
    wait(ROOT / "frozen.json")
    start = time.monotonic()
    stamp = digest(ROOT / "frozen.json")
    inference = Inference(Model(STATES))
    (ROOT / "segments").mkdir(exist_ok=True)
    prev = None
    count = 0
    elapsed = 0
    for task, get, identity, c, bs, a, b in pieces():
        dest = folder(task, a)
        try:
            dest.mkdir()
        except FileExistsError:
            continue
        if c != prev:
            graph = Replay(inference, torch.randn(bs, c, 192, device="cuda"))
            prev = c
        t = time.monotonic()
        parts = []
        for i in range(a, b, bs):
            x = get(np.arange(i, min(i + bs, b))).mT.contiguous()
            if len(x) < bs:
                x = torch.cat([x, x[:1].expand(bs - len(x), -1, -1)])
            parts.append(graph(x)[: min(b - i, bs)])
        z = torch.cat(parts).cpu().numpy()
        seconds = time.monotonic() - t
        elapsed += seconds
        assert len(z) == b - a and np.isfinite(z).all()
        p = dest / "scores.npy"
        np.save(p, z)
        write(
            dest / "done.json",
            dict(
                task=task,
                start=a,
                end=b,
                identity=identity,
                worker=device,
                columns=inference.names,
                seconds=seconds,
                stamp=stamp,
                sha=digest(p),
            ),
        )
        count += len(z)
        print(task, a, b, seconds, time.monotonic() - start)
    write(
        ROOT / f"public{device}.json",
        dict(
            n=count,
            inference=elapsed,
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("done", device, count)


def seal():
    for i in range(4):
        wait(ROOT / f"public{i}.json")
    stamp = digest(ROOT / "frozen.json")
    root = ROOT / "scores"
    root.mkdir(exist_ok=True)
    tasks = {}
    blocks = {}
    for task, get, identity, c, bs, a, b in pieces():
        dest = folder(task, a)
        d = read(dest / "done.json")
        assert (d["task"], d["start"], d["end"], d["identity"], d["stamp"]) == (
            task,
            a,
            b,
            identity,
            stamp,
        )
        assert d["sha"] == digest(dest / "scores.npy")
        if not blocks:
            cols = d["columns"]
        assert cols == d["columns"]
        blocks.setdefault(task, []).append(dest)
    assert len(blocks) == 67
    for task, items in blocks.items():
        z = np.concatenate([np.load(p / "scores.npy") for p in items])
        path = root / (task + ".npy")
        np.save(path, z)
        tasks[task] = dict(
            n=len(z),
            sha=digest(path),
            lengths=[
                read(p / "done.json")["end"] - read(p / "done.json")["start"]
                for p in items
            ],
        )
    write(ROOT / "seal.json", dict(stamp=stamp, columns=cols, tasks=tasks))


@torch.no_grad()
def replay():
    from .model import parent

    start = time.monotonic()
    seal_doc = read(ROOT / "seal.json")
    net = Inference(Model(STATES))
    cols = seal_doc["columns"]
    errors = []
    tf_diff = []
    for task, get, panels, _ in entries("Z"):
        z = np.load(ROOT / "scores" / (task + ".npy"))
        old = np.load(parent.ROOT / "TF/Z" / (task + ".npy"))
        tf_diff.append(float(abs(old - z[:, cols.index(TF)]).max()))
        ix = [0, len(z) - 1]
        for i in np.cumsum(seal_doc["tasks"][task]["lengths"])[:-1]:
            ix.extend([i - 1, i])
        x = get(panels["public"][0] + np.array(ix)).mT.contiguous()
        current = net(x).cpu().numpy()
        raw = net.net.tf(x, x.isfinite())["system"].cpu().numpy()
        assert np.array_equal(raw, current[:, cols.index(TF)])
        errors.append(np.abs(z[ix] - current).max(axis=0))
    vals = np.max(errors, axis=0)
    result = dict(
        max_errors=dict(zip(cols, vals.tolist())),
        tf_full=max(tf_diff),
        n=sum(2 * len(v["lengths"]) for v in seal_doc["tasks"].values()),
        seconds=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )
    print("replay", max(tf_diff), max(vals[:35]))
    write(ROOT / "replay.json", result)
    assert max(tf_diff) < 0.002 and max(vals[:35]) < 0.002
    write(ROOT / "verified.json", dict(seal=digest(ROOT / "seal.json")))


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "seal":
        seal()
        replay()
    else:
        worker(int(sys.argv[1]))
