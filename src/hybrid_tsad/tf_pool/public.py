"""Shared GPU inference on the exact V3 batches and segment boundaries, no labels."""

import sys
import time
import numpy as np
import torch
from ..tf_multiscale.public import pieces, entries, Replay, wait
from .common import folder, YEARS, CFG, V3, read, digest, write
from .model import Model, STATES
from .scores import Engine, weak, ALL


class Batch:
    def __init__(self, seed):
        root = folder(seed)
        assert read(root / "frozen.json")["heads"] == digest(root / "heads.json")
        self.net = Model(seed, STATES)
        self.engine = Engine(self.net.tf.bias, read(root / "heads.json"))

    def __call__(self, x):
        z, _, r, _ = self.net(x, detail=True)
        sy, _, comp = self.engine(z, weak(r))
        self.names = [*ALL, *comp]
        return torch.stack([sy[k] for k in ALL] + list(comp.values()), 1)


def dest_at(ROOT, task, i):
    return ROOT / "segments" / (task + "_" + str(i))


@torch.no_grad()
def worker(seed, device):
    ROOT = folder(seed)
    wait(ROOT / "frozen.json")
    start = time.monotonic()
    stamp = digest(ROOT / "frozen.json")
    inference = Batch(seed)
    (ROOT / "segments").mkdir(exist_ok=True)
    prev = None
    count = 0
    elapsed = 0
    for task, get, identity, c, bs, a, b in pieces():
        dest = dest_at(ROOT, task, a)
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


def seal(seed):
    ROOT = folder(seed)
    for i in range(4):
        wait(ROOT / f"public{i}.json")
    stamp = digest(ROOT / "frozen.json")
    root = ROOT / "scores"
    root.mkdir(exist_ok=True)
    tasks = {}
    blocks = {}
    for task, get, identity, c, bs, a, b in pieces():
        dest = dest_at(ROOT, task, a)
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
def replay(seed):
    start = time.monotonic()
    root = folder(seed)
    doc = read(root / "seal.json")
    cols = doc["columns"]
    independent = Batch(seed)
    from .inference import Endpoint

    deploy = Endpoint(seed)
    old = read(V3 / "seal.json")
    errors = []
    single = []
    previous = {}
    n = 0
    for key, get, p, _ in entries("Z"):
        path = root / "scores" / (key + ".npy")
        assert digest(path) == doc["tasks"][key]["sha"]
        data = np.load(path)
        n += len(data)
        assert doc["tasks"][key]["lengths"] == old["tasks"][key]["lengths"]
        if seed == 2025:
            bank = V3 / "scores" / (key + ".npy")
            assert digest(bank) == old["tasks"][key]["sha"]
            v = np.load(bank)
            for k, t in [
                ("B0", "back32"),
                ("A0", "AR-MS.ResMS"),
                *[
                    (q, q)
                    for q in (
                        "T0.raw",
                        "T0.Res4",
                        "AR16.ResMS",
                        "AR16.Res16",
                        "back16",
                        "backOther",
                    )
                ],
            ]:
                previous[k] = max(
                    previous.get(k, 0.0),
                    float(
                        abs(
                            data[:, cols.index(k)] - v[:, old["columns"].index(t)]
                        ).max()
                    ),
                )
        else:
            v = np.load(folder(2025) / "scores" / (key + ".npy"))
            for k in ["W", "W1"]:
                assert np.array_equal(data[:, cols.index(k)], v[:, cols.index(k)])
        cuts = np.cumsum([0, *doc["tasks"][key]["lengths"]])
        ids = np.column_stack([cuts[:-1], cuts[1:] - 1]).ravel()
        x = get(p["public"][0] + ids).mT.contiguous()
        out = independent(x).cpu().numpy()
        b3 = deploy(x).cpu().numpy()
        single.extend(abs(data[ids, cols.index("B3")] - b3).tolist())
        errors.append(abs(out - data[ids]).max(0))
    maximum = np.max(errors, axis=0)
    assert n == CFG["public"]["n"]
    audit = dict(
        windows=n,
        seams=len(single),
        max_errors=dict(zip(cols, maximum.tolist())),
        single=max(single),
        old=previous,
        seconds=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )
    write(root / "replay.json", audit)
    print(seed, n, max(single), max(maximum[: len(ALL)]), previous)
    assert max(single) < 0.002 and max(previous.values(), default=0) < 0.002
    assert max(maximum[: len(ALL)]) < 0.002
    write(root / "verified.json", dict(seal=digest(root / "seal.json")))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for year in YEARS:
        if sys.argv[1] == "seal":
            seal(year)
            replay(year)
        else:
            torch.cuda.reset_peak_memory_stats()
            worker(year, int(sys.argv[1]))
