"""Numeric-only shared scoring, exact axes and per-shard seals."""

import fcntl, os, sys, time
from functools import lru_cache
import numpy as np
import torch
from .numeric import records, numeric
from .plan import (
    ROOT,
    SRC,
    ARMS,
    SEEDS,
    read,
    write,
    digest,
    manifest,
    verify,
    sha,
)
from .training import Graph
from .inference import Panel
from .check import compare
from .banks import other, weak, timing
from ..tf_multiscale.evaluate import select_data
from ..lag_masked.data import Source
from ..tf_pool.common import folder as history


def freeze():
    parents = read(ROOT / "parents.json")
    assert set(parents) == {j["init"] for j in manifest()["v10"]}
    trained = []
    for j in manifest()["v10"]:
        d = ROOT / j["run"]
        t = read(d / "done.json")
        parent = parents[j["init"]]
        assert t["completed"] == 2000 and t["sha"] == digest(d / "final.pt")
        assert t["parent_sha"] == parent["init"] and t["ratio"] == parent["eta"]
        assert (
            t["trace"] == digest(d / "trace.json")
            and len(read(d / "trace.json")) == 2000
        )
        assert (
            t["identity"] == parent["identity"]
            and t["auxiliary"]
            == read(ROOT / "slots" / j["arm"] / "done.json")["positions"]
        )
        trained.append(t)
    verify("v10", trained)
    assert len({t["sha"] for t in trained}) == 45
    assert len({t["source"] for t in trained}) == 1
    assert len({t["auxiliary"] for t in trained}) == 3
    verify("v9", [read(ROOT / j["run"] / "done.json") for j in manifest()["v9"]])
    write(
        ROOT / "trained.json",
        dict(parents=digest(ROOT / "parents.json"), receipts=trained),
    )


def tasks():
    lock = read(ROOT / "lock.json")
    for seed in SEEDS:
        yield dict(seed=seed, name="select")
        yield dict(seed=seed, name="controlled")
    items = sorted(
        records(),
        key=lambda a: (a[0].startswith("sk_"), a[0].startswith("machine-"), a[0]),
    )
    for seed in SEEDS:
        for name, (lo, hi), origin, stamp, file in items:
            assert [lo, hi] == lock["public"][name]
            query = lock["devices"].get(name, {}).get("query")
            if query:
                assert lo <= query[0] < hi
            stop = max(hi, query[1]) if query else hi
            # Preserve the four V6 lanes, with a separate QUERY-only tail.
            from ..lag_masked.data import INPUT

            channels = (
                8
                if name.startswith("sk_")
                else np.load(INPUT / name / "numeric.npy", mmap_mode="r").shape[-1]
            )
            bs = 2048 // channels
            step = bs * max(1, 16384 // bs)
            breaks = [lo + (hi - lo) * i // 4 for i in range(5)] + [stop]
            for a, b in (
                (i, min(i + step, r))
                for lft, r in zip(breaks, breaks[1:])
                for i in range(lft, r, step)
            ):
                yield dict(
                    seed=seed,
                    name=name,
                    a=a,
                    b=b,
                    origin=origin,
                    stamp=stamp,
                    file=file,
                    query=query,
                    public=[lo, hi],
                    ends=sha(np.arange(a, b, dtype="<i8").tobytes()),
                )


def folder(j):
    d = ROOT / "scores" / str(j["seed"]) / j["name"]
    return d / str(j["a"]) if "a" in j else d


def chunk(x, size):
    if len(x) == size:
        return x
    return torch.cat([x, x[:1].expand(size - len(x), -1, -1)])


def independent(panel, b, values):
    out = {}
    for k, net in panel.nets.items():
        diff = net(b) - values[:, panel.keys.index(k)]
        out[k] = float(diff.abs().max())
    assert max(out.values()) < 0.002, out
    return out


@torch.no_grad()
def calibrate(k, d):
    panel = Panel(k, ("Z", *ARMS))
    all_scores = []
    checks = []
    for role, x in select_data(Source()):
        data = []
        for j, b in enumerate(x.split(12)):
            y = panel(b)
            if j == 0:
                checks.append(independent(panel, b, y))
            data.append(y)
        all_scores.append(torch.cat(data).cpu().numpy())
    v = np.concatenate(all_scores)
    assert len(v) == 511 and np.isfinite(v).all()
    np.save(d / "scores.npy", v)
    cuts = dict(zip(panel.keys, np.quantile(v, 0.95, axis=0).tolist()))
    original = read(history(k) / "frozen.json")["thresholds"]
    assert abs(cuts["Z0.Z"] - original["B3"]) < 1e-5
    return dict(
        names=panel.keys, cuts=cuts, checks=checks, n=511, sha=digest(d / "scores.npy")
    )


@torch.no_grad()
def mechanisms(k, d):
    panel = Panel(k, ("Z", *ARMS), True)
    raw = torch.randn(128, 8, 192, device="cuda")
    direct = Graph(lambda x: (panel(x),), raw)
    labels = panel.keys

    def normal(block):
        b = torch.from_numpy(np.ascontiguousarray(block.reshape(-1, 8, 192))).cuda()
        z = torch.cat([direct(chunk(x, 128))[0][: len(x)] for x in b.split(128)])
        return z.cpu().numpy().reshape(*block.shape[:-2], -1)

    cache = {}
    for i in range(6):
        for name in ("historical", "confirm", "new"):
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
    swap = Graph(lambda x, y: (panel(x, y),), raw, raw.flip(0))
    alt_names = panel.keys
    for i in range(6):
        for label in ("old", "new"):
            for j in range(3):
                x, ids = timing(label, i, j)
                key = f"t_{label}_{i}_{j}"
                assert len(ids) == 96
                cache["receiver_" + key] = ids
                b = torch.from_numpy(x).cuda()
                cache[key] = torch.stack([complete(t)[0] for t in b]).cpu().numpy()
                cache["swap_" + key] = (
                    torch.stack([swap(b[c], b[3 - c])[0] for c in range(4)])
                    .cpu()
                    .numpy()
                )
                if i == j == 0:
                    compare(panel, b[0][:3], b[3][:3])
                    compare(panel, b[0][:3])
                # The direct comparator exchange cannot change forecasts or the historical W.
                for col in ["own", "W"] + [s for s in labels if s.startswith("joint.")]:
                    assert np.array_equal(
                        cache[key][..., labels.index(col)],
                        cache["swap_" + key][..., alt_names.index(col)],
                    )
    for name, x in cache.items():
        if name != "labels":
            assert np.isfinite(x).all()
    np.savez(d / "bank.npz", **cache)
    return dict(names=labels, alternate=alt_names, sha=digest(d / "bank.npz"))


@lru_cache(maxsize=2)
def source(name, origin, stamp, file):
    return numeric(name, origin, stamp, file)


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
        arms = (
            ("Z", "S", "SMD-U" if c == 38 else "PSM-U") if j["query"] else ("Z", *ARMS)
        )
        key = (k, c, arms)
        if key != self.last:
            self.graph = None
            self.panel = None
            torch.cuda.empty_cache()
            self.panel = Panel(k, arms)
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
        assert y[:, cols.index("diag.permute")].abs().max() < 5e-5
        scores = y.cpu().numpy()
        np.save(d / "scores.npy", scores)
        return dict(
            names=cols, sha=digest(d / "scores.npy"), seams=checks, n=len(y), channels=c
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
                    code=digest(SRC / "inference.py"),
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
