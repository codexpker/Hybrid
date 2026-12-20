"""Shared scoring with numeric inputs only. Lock the entire training matrix first."""

import fcntl
import os
import sys
import time

import numpy as np
import torch

from ..lag_masked.data import Source
from ..tf_adaptive.banks import other
from ..tf_five.score import chunk, source, tasks
from ..tf_five.training import Graph
from ..tf_multiscale.evaluate import select_data
from .banks import timing, weak
from .model import Endpoint
from .panel import LOCAL, Panel
from .plan import REF, ROOT, SEEDS, SRC, STATES, digest, jobs, read, write
from .plan import v12 as prior


def freeze():
    rows = []
    for j in jobs():
        d = ROOT / j["run"]
        t = read(d / "done.json")
        assert all(j[x] == t[x] for x in j) and t["completed"] == 1200 and t["reload"]
        assert t["lock"] == digest(ROOT / "lock.json")
        assert t["sha"] == digest(d / "final.pt") and t["trace"] == digest(
            d / "trace.json"
        )
        assert len(read(d / "trace.json")) == 1200
        assert all(digest(SRC / key) == v for key, v in t["code"].items())
        rows.append(t)
    for k in SEEDS:
        assert len({r["initial"] for r in rows if r["seed"] == k}) == 1
    assert len(rows) == 15 and sum(r["completed"] for r in rows) == 18000
    write(ROOT / "trained.json", rows)


def archived(d):
    p = prior.ROOT / d.relative_to(ROOT)
    m = read(p / "done.json")
    assert digest(p / "scores.npy") == m["sha"]
    return m, np.load(p / "scores.npy")[:, [m["names"].index(n) for n in REF]]


def parity(d, cols, v):
    _, a = archived(d)
    result = {
        n: float(np.abs(v[:, cols.index(n)] - a[:, i]).max()) for i, n in enumerate(REF)
    }
    assert max(result.values()) < 2e-5, result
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
            y = panel(b)[0]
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
    direct = Graph(lambda x: panel(x), raw)
    labels = panel.keys
    cached = Graph(
        lambda x, z: panel.cached(x, z, True), raw, raw.new_zeros(128, len(REF))
    )
    prior_dir = prior.ROOT / d.relative_to(ROOT)
    doc = read(prior_dir / "done.json")
    assert digest(prior_dir / "bank.npz") == doc["sha"]
    orig = np.load(prior_dir / "bank.npz")
    cache = {}
    hist = {}

    def normal(key, block, ids):
        b = torch.from_numpy(np.ascontiguousarray(block.reshape(-1, 8, 192))).cuda()
        use = key in orig.files
        if use:
            assert np.array_equal(ids, orig["receiver_" + key])
            a = orig[key].reshape(len(b), -1)[:, [doc["names"].index(n) for n in REF]]
            a = torch.from_numpy(a.copy()).cuda()
        vals = []
        diag = []
        for j, x in enumerate(b.split(128)):
            padded = chunk(x, 128)
            if use:
                r = a[j * 128 : j * 128 + len(x)]
                r = torch.cat([r, r[:1].expand(128 - len(x), -1)])
                y, z = cached(padded, r)
                if j == 0:
                    ref = direct(padded)[0]
                    hist[key] = float(abs(y - ref).max())
                    assert hist[key] < 2e-5, (key, hist[key])
            else:
                y, z = direct(padded)
            diag.append(z[: len(x)])
            vals.append(y[: len(x)])
        detail = torch.cat(diag).cpu().numpy()
        idx = np.broadcast_to(ids, block.shape[:-2]).reshape(-1)
        cache["local_" + key] = detail[np.arange(len(idx)), idx].reshape(
            *block.shape[:-2], -1
        )
        cache[key] = torch.cat(vals).cpu().numpy().reshape(*block.shape[:-2], -1)
        cache["receiver_" + key] = ids

    for i in range(6):
        for name in ("historical", "confirm", "new", "fresh", "v12", "v13"):
            x, ids = weak(name, i)
            normal(f"{name}_{i}", x, ids)
        print("weak", i, flush=True)
    x, ids, meta = other()
    assert np.array_equal(meta, orig["labels"])
    normal("ctrl", x, ids)
    cache["labels"] = meta
    raw = torch.randn(96, 8, 192, device="cuda")
    complete = Graph(lambda x: panel(x), raw)
    swap = Graph(lambda x, y: (panel(x, y),), raw, raw.flip(0))
    alt = panel.keys
    for i in range(6):
        for tag in ("old", "new", "fresh", "v12", "v13"):
            for j in range(3):
                x, ids = timing(tag, i, j)
                key = f"t_{tag}_{i}_{j}"
                cache["receiver_" + key] = ids
                assert x.shape == (4, 96, 8, 192)
                b = torch.from_numpy(x).cuda()
                values, w = map(torch.stack, zip(*(complete(t) for t in b)))
                cache[key] = values.cpu().numpy()
                cache["local_" + key] = w.cpu().numpy()[:, np.arange(96), ids]
                cache["swap_" + key] = (
                    torch.stack([swap(b[u], b[3 - u])[0] for u in range(4)])
                    .cpu()
                    .numpy()
                )
                for token in ["eo", "ej"]:
                    np.testing.assert_array_equal(
                        cache[key][..., labels.index(token)],
                        cache["swap_" + key][..., alt.index(token)],
                    )
                if tag != "v13":
                    for path, cols, old_cols in [
                        (key, labels, doc["names"]),
                        ("swap_" + key, alt, doc["alternate"]),
                    ]:
                        old = orig[path]
                        new = cache[path]
                        err = max(
                            float(
                                abs(
                                    old[..., old_cols.index(n)]
                                    - new[..., cols.index(n)]
                                ).max()
                            )
                            for n in cols
                            if n.removeprefix("sync.") in REF
                            if n in old_cols
                        )
                        assert err < 2e-5, (path, err)
                        hist[path] = err
        print("timing", i, flush=True)
    assert all(np.isfinite(v).all() for key, v in cache.items() if key != "labels")
    np.savez(d / "bank.npz", **cache)
    return dict(
        local=LOCAL,
        names=labels,
        alternate=alt,
        history=hist,
        sha=digest(d / "bank.npz"),
    )


class Shards:
    def __init__(self):
        self.last = None

    @torch.no_grad()
    def __call__(self, j, d):
        name = j["name"]
        k = j["seed"]
        a, b = j["a"], j["b"]
        get = source(name, j["origin"], j["stamp"], j["file"])
        hist, basis = archived(d)
        assert hist["job"] == j
        basis = torch.from_numpy(basis.copy()).cuda()

        def refs(start, n):
            u = basis[start - a : start - a + n]
            return torch.cat([u, u[:1].expand(batch - len(u), -1)])

        c = get(np.array([a])).shape[1]
        batch = 2048 // c
        key = (k, c)
        if key != self.last:
            self.graph = None
            self.panel = None
            torch.cuda.empty_cache()
            self.panel = Panel(k)
            self.graph = Graph(
                lambda x, r: (self.panel.cached(x, r),),
                torch.randn(batch, c, 192, device="cuda"),
                basis.new_zeros(batch, len(REF)),
            )
            self.last = key
        result = []
        for start in range(a, b, batch):
            x = get(np.arange(start, min(start + batch, b)))
            z = self.graph(chunk(x, batch), refs(start, len(x)))[0]
            result.append(z[: len(x)])
        y = torch.cat(result)
        # Replay complete edge batches natively. Preserve their masks, padding and batch shapes.
        checks = []
        for st in sorted(set([a, a + (b - a - 1) // batch * batch])):
            x = get(np.arange(st, min(st + batch, b)))
            z = self.panel.cached(chunk(x, batch), refs(st, len(x)))[: len(x)]
            if st == a:
                native = self.panel(chunk(x, batch))[0][: len(x)]
                err = float((native - z).abs().max())
                assert err < 2e-5, (j, err)
                checks.append(err)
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
                    score_code=digest(SRC / "score.py"),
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
