"""Shared scoring with numeric inputs only. Lock the entire training matrix first."""

import fcntl, os, sys, time
import numpy as np
import torch
from ..tf_five.score import source, chunk, tasks
from ..tf_five.training import Graph
from ..tf_multiscale.evaluate import select_data
from ..lag_masked.data import Source
from .plan import ROOT, SRC, SEEDS, STATES, C, D, ORDER, base, jobs, read, write, digest
from .model import Endpoint
from .panel import Panel
from .banks import other, weak, timing


def freeze():
    rows = []
    for j in jobs():
        d = ROOT / j["run"]
        t = read(d / "done.json")
        assert all(j[x] == t[x] for x in j) and t["completed"] == 1200 and t["reload"]
        assert t["registration"] == digest(ROOT / "lock.json")
        assert t["sha"] == digest(d / "final.pt") and t["trace"] == digest(
            d / "trace.json"
        )
        assert len(read(d / "trace.json")) == 1200
        assert all(digest(SRC / key) == v for key, v in t["code"].items())
        rows.append(t)
    for k in SEEDS:
        a = [t for t in rows if t["seed"] == k and t["kind"] == "H1"]
        assert len({t["initial"] for t in a}) == 1 and len(a) == 15
    assert len({t["sha"] for t in rows}) == 51
    write(ROOT / "trained.json", rows)


def parity(d, cols, v):
    prev = base.ROOT / d.relative_to(ROOT)
    meta = read(prev / "done.json")
    assert digest(prev / "scores.npy") == meta["sha"]
    data = np.load(prev / "scores.npy")
    result = {
        n: float(np.abs(v[:, cols.index(n)] - data[:, meta["names"].index(q)]).max())
        for n, q in [
            (C, "C.Z"),
            (D, "D.Z"),
            ("Z0", "Z0.Z"),
            ("ej", "joint.C.Z"),
            ("eo", "own"),
            ("W", "W"),
            ("W1", "W1"),
            ("screenD", "noErrors"),
        ]
    }
    assert max(result.values()) < 2e-4, result
    return result


def folder(j):
    d = ROOT / "scores" / str(j["seed"]) / j["name"]
    return d / str(j["a"]) if "a" in j else d


def independent(panel, b, values):
    out = {}
    for k in STATES:
        net = Endpoint(panel.seed, k)
        diff = net(b) - values[:, panel.keys.index(k)]
        out[k] = float(diff.abs().max())
    assert max(out.values()) < 0.002, out
    return out


@torch.no_grad()
def calibrate(k, d):
    panel = Panel(k)
    panel.seed = k
    all_scores = []
    checks = []
    for role, x in select_data(Source()):
        data = []
        for j, b in enumerate(x.split(12)):
            y = panel(b)
            if j == 0 and not checks:
                checks.append(independent(panel, b, y))
            data.append(y)
        all_scores.append(torch.cat(data).cpu().numpy())
    v = np.concatenate(all_scores)
    assert len(v) == 511 and np.isfinite(v).all()
    np.save(d / "scores.npy", v)
    cuts = dict(zip(panel.keys, np.quantile(v, 0.95, axis=0).tolist()))
    old = parity(d, panel.keys, v)
    return dict(
        names=panel.keys,
        cuts=cuts,
        history=old,
        checks=checks,
        n=511,
        sha=digest(d / "scores.npy"),
    )


@torch.no_grad()
def mechanisms(k, d):
    panel = Panel(k)
    raw = torch.randn(128, 8, 192, device="cuda")
    direct = Graph(lambda x: (panel(x),), raw)
    labels = panel.keys

    def normal(block):
        b = torch.from_numpy(np.ascontiguousarray(block.reshape(-1, 8, 192))).cuda()
        z = torch.cat([direct(chunk(x, 128))[0][: len(x)] for x in b.split(128)])
        return z.cpu().numpy().reshape(*block.shape[:-2], -1)

    cache = {}
    for i in range(6):
        for name in ("historical", "confirm", "new", "fresh"):
            data, ids = weak(name, i)
            key = f"{name}_{i}"
            cache[key] = normal(data)
            cache["receiver_" + key] = ids
            print(name, i, flush=True)
    x, ids, meta = other()
    cache["ctrl"] = normal(x)
    cache["receiver_ctrl"] = ids
    cache["labels"] = meta
    return finish_timing(k, d, panel, labels, cache)


@torch.no_grad()
def finish_timing(k, d, panel, labels, cache):
    # The archived timing task ran whole 96-example cells, with no padding.
    raw = torch.randn(96, 8, 192, device="cuda")
    complete = Graph(lambda x: (panel(x),), raw)
    assert labels == panel.keys
    swap = Graph(lambda x, y, w: (panel(x, y, w),), raw, raw.flip(0), raw[:, :4, 0])
    alt_names = panel.keys
    for i in range(6):
        for label in ("old", "new", "fresh"):
            for j in range(3):
                x, ids = timing(label, i, j)
                key = f"t_{label}_{i}_{j}"
                assert len(ids) == 96
                cache["receiver_" + key] = ids
                b = torch.from_numpy(x).cuda()
                direct = torch.stack([complete(t)[0] for t in b])
                cache[key] = direct.cpu().numpy()
                w = direct[..., [labels.index("a." + r) for r in ORDER]]
                cache["swap_" + key] = (
                    torch.stack([swap(b[c], b[3 - c], w[c])[0] for c in range(4)])
                    .cpu()
                    .numpy()
                )
                for col in ["eo", "ej", "W"]:
                    assert np.array_equal(
                        cache[key][..., labels.index(col)],
                        cache["swap_" + key][..., alt_names.index(col)],
                    )
    for name, x in cache.items():
        if name != "labels":
            assert np.isfinite(x).all()
    np.savez(d / "bank.npz", **cache)
    return dict(names=labels, alternate=alt_names, sha=digest(d / "bank.npz"))


class Shards:
    def __init__(self):
        self.last = None

    @torch.no_grad()
    def __call__(self, j, d):
        name = j["name"]
        k = j["seed"]
        a, b = j["a"], j["b"]
        get = source(name, j["origin"], j["stamp"], j["file"])
        c = get(np.array([a])).shape[1]
        batch = 2048 // c
        key = (k, c)
        if key != self.last:
            self.graph = None
            self.panel = None
            torch.cuda.empty_cache()
            self.panel = Panel(k)
            self.graph = Graph(
                lambda x: (self.panel(x),), torch.randn(batch, c, 192, device="cuda")
            )
            self.last = key
        result = []
        for start in range(a, b, batch):
            x = get(np.arange(start, min(start + batch, b)))
            z = self.graph(chunk(x, batch))[0]
            result.append(z[: len(x)])
        y = torch.cat(result)
        # Replay complete edge batches natively. Preserve their masks, padding and batch shapes.
        checks = []
        for st in sorted(set([a, a + (b - a - 1) // batch * batch])):
            x = get(np.arange(st, min(st + batch, b)))
            z = self.panel(chunk(x, batch))[: len(x)]
            diff = float((z - y[st - a : st - a + len(x)]).abs().max())
            assert diff < 2e-5
            checks.append(diff)
        cols = self.panel.keys
        assert y.shape == (b - a, len(cols)) and torch.isfinite(y).all()

        scores = y.cpu().numpy()
        np.save(d / "scores.npy", scores)
        return dict(
            history=parity(d, cols, scores),
            names=cols,
            sha=digest(d / "scores.npy"),
            seams=checks,
            n=len(y),
            channels=c,
        )


def work():
    jobs = list(tasks())
    runner = Shards()
    stamp = digest(ROOT / "trained.json")
    for j in jobs:
        d = folder(j)
        d.mkdir(exist_ok=True, parents=True)
        if (d / "done.json").exists():
            continue
        with (d / "lease").open("a") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (d / "done.json").exists():
                continue
            t = time.time()
            k = j["seed"]
            print("begin", j["name"], k, j.get("a"), flush=True)
            if j["name"] == "select":
                out = calibrate(k, d)
            elif j["name"] == "controlled":
                out = mechanisms(k, d)
            else:
                out = runner(j, d)
            write(
                d / "done.json",
                dict(
                    job=j,
                    trained=stamp,
                    code=digest(SRC / "panel.py"),
                    device=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    start=t,
                    seconds=time.time() - t,
                    **out,
                ),
            )
            print("done", j["name"], time.time() - t, flush=True)


if __name__ == "__main__":
    if "freeze" in sys.argv:
        freeze()
    else:
        work()
