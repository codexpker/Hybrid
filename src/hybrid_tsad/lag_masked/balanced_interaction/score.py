"""Frozen evaluation. Shared exposure is scored once, split only after banking."""

import argparse
from time import monotonic
import numpy as np
import torch
from .. import correspondence_predict as fast
from ..time_generic_attribution import score as old
from ..time_generic_attribution.design import info, digest
from .design import Cell, cells, NAMES


class Endpoint(Cell):
    """Descriptor for the archived common inference and bank readers."""

    rep = "Time"
    new = True

    @property
    def name(self):
        return self.tag

    @property
    def objective(self):
        return self.arm

    @property
    def controlled(self):
        return self.work / "mechanism"

    @property
    def proxy(self):
        return self.work / "proxy.npz"

    @property
    def banks(self):
        return self.work / "banks" / self.tag


def endpoints(kind=None):
    for c in cells(kind):
        yield Endpoint(**c.meta)


def load(c):
    sha = c.identity()
    m, h = old.net(c)
    assert h == sha and m.model_type == "innovation_C"
    return m, h


@torch.no_grad()
def proxy(c, m, sha):
    from .quartets import bank, folder

    if c.proxy.with_suffix(".json").exists():
        assert info(c.proxy.with_suffix(".json"))["model"] == sha
        return
    t0 = monotonic()
    data = {}
    files = {}
    for d in c.sources:
        for role in ("seen", "held"):
            key = NAMES[d] + "_" + role
            b = bank(d, role, True)
            files[key] = digest(folder(d, role) / "done.json")
            masks = fast.evaluation_masks(b.shape[-1], "cuda")
            blocks = []
            for row in range(0, len(b), 4):
                x = torch.tensor(
                    b[row : row + 4].reshape(-1, 192, b.shape[-1]), device="cuda"
                )
                vals = []
                for mask in masks:
                    out = m(x, mask.expand(len(x), -1, -1), loss=False, diagnose=True)
                    risks = [
                        (out[name].flatten(-2) - x.mT).square().mean((1, 2))
                        for name in ["own", "reconstruction"]
                    ]
                    vals.append(torch.stack([out["score"], *risks], -1))
                blocks.append(torch.stack(vals, 1).reshape(-1, 4, 5, 3))
            result = torch.cat(blocks).cpu().numpy()
            assert result.shape == (360, 4, 5, 3) and np.isfinite(result).all()
            data[key] = result
            print(c.tag, key, round(monotonic() - t0, 2), flush=True)
    old.publish(
        c.proxy,
        dict(
            model=sha,
            inputs=files,
            fields=["score", "own_mse", "joint_mse"],
            seconds=monotonic() - t0,
        ),
        **data,
    )


def controlled(c):
    from .. import generic_mechanism as gm

    # 2025 is the fixed synthetic evaluation stream. The training identity is c.
    t0 = monotonic()
    sha = c.identity()
    banks, clean = gm.g.timing.BANKS, gm.g.timing.CLEAN
    route = dict(FILES=gm.FILES, OUT=gm.g.OUT, model=gm.model, network=gm.g.network)
    try:
        gm.FILES = c.controlled
        gm.g.OUT = c.work
        gm.model = lambda name: load(c)
        gm.g.network = lambda name, seed: load(c)
        gm.g.main("fixed", 2025)
        path = c.controlled / "positive/fixed/done.json"
        if not path.exists():
            gm.strong("fixed")
        assert (
            info(path)["model"]
            == sha
            == info(c.controlled / "fixed2025/done.json")["model"]
        )
    finally:
        gm.g.timing.BANKS, gm.g.timing.CLEAN = banks, clean
        gm.FILES, gm.g.OUT, gm.model, gm.g.network = route.values()
    print(c.tag, "controlled", round(monotonic() - t0, 2), flush=True)


def characterize(c):
    m, sha = load(c)
    if c.kind == "real":
        old.source(c, m, sha)
    proxy(c, m, sha)
    del m
    torch.cuda.empty_cache()
    controlled(c)


@torch.no_grad()
def chunk(c, sha, task, get, panels, identity, part, parts, scorer, path):
    from ..time_adapt_score import FIELDS

    start, stop = old.bounds(panels, part, parts)
    t0 = monotonic()
    n = scorer.n
    chunks = []
    err = 0.0
    for i in range(start, stop, n):
        x = get(np.minimum(np.arange(i, i + n), stop - 1))
        scorer.x.copy_(x)
        scorer.graph.replay()
        scores = scorer.result
        if (i - start) % (512 * n) == 0 or i + n >= stop:
            err = max(
                err, fast.validate(scores[:, :3], fast.predict(scorer.m, x, fast.full))
            )
        chunks.append(scores.clone())
        if i == start + 30 * n:
            torch.cuda.synchronize()
            print(
                c.tag,
                task,
                "windows/s",
                round(31 * n / (monotonic() - t0), 1),
                flush=True,
            )
    values = torch.cat(chunks)[: stop - start].cpu().numpy()
    assert values.shape == (stop - start, len(FIELDS)) and np.isfinite(values).all()
    np.testing.assert_allclose(
        values[:, 0], values[:, 5] + values[:, 6], atol=1e-6, rtol=1e-6
    )
    meta = dict(
        model=sha,
        tag=c.tag,
        task=task,
        input=identity,
        start=start,
        stop=stop,
        panels=panels,
        fields=FIELDS,
        seconds=monotonic() - t0,
        error=err,
        peak=torch.cuda.max_memory_allocated(),
        batch=n,
    )
    old.publish(path, meta, values=values)
    print(c.tag, path.stem, len(values), round(meta["seconds"], 2), flush=True)


@torch.no_grad()
def public(c):
    from ..time_adapt_score import Scorer
    from ..innovation_real import entries

    c.banks.mkdir(exist_ok=True, parents=True)
    net, sha = load(c)
    last = None
    for task, get, panels, identity in entries("Z"):
        ref = info(fast.OLD / "banks/D/Z" / (task + ".json"))
        assert ref["input"] == identity and ref["panels"] == panels
        n = 6 if task == "SWAT" else 1
        for i in range(n):
            path = c.banks / (task + ("" if n == 1 else f"_{i}of6") + ".npz")
            ready = path.with_suffix(".json")
            if ready.exists():
                continue
            lock = path.with_suffix(".claim")
            try:
                lock.touch(exist_ok=False)
            except FileExistsError:
                continue
            try:
                if ready.exists():
                    continue
                lo, _ = old.bounds(panels, i, n)
                w = get(np.array([lo])).shape[-1]
                if w != last:
                    scorer = Scorer(net, w, 96)
                    last = w
                chunk(c, sha, task, get, panels, identity, i, n, scorer, path)
            finally:
                lock.unlink()


def worker(lane):
    """Take unfinished shards across the nine completed real models."""
    order = list(endpoints("real"))
    # Distribute expensive PSM and SWaT shards before taking the remaining work.
    order = order[lane:] + order[:lane]
    while True:
        jobs = []
        for c in order:
            if not c.endpoint.with_name("done.json").exists():
                continue
            remain = (
                72
                - len(list(c.banks.glob("*.json")))
                - len(list(c.banks.glob("*.claim")))
            )
            if remain > 0:
                jobs.append((remain, c))
        if not jobs:
            return
        public(max(jobs, key=lambda x: x[0])[1])


def infer(weight, sha, windows, output, device="cpu", batch=16):
    # Require the current architecture and an intact endpoint before inference.
    if digest(weight) != sha:
        raise ValueError("Checkpoint digest mismatch")
    ck = torch.load(weight, map_location="cpu", weights_only=True)
    if (
        ck["step"] != 2000
        or ck["model_type"] != "innovation_C"
        or ck["objective"] not in ("Normal", "Pair", "Interaction")
    ):
        raise ValueError("Expected a registered terminal Time continuation")
    return old.infer(weight, sha, windows, output, device, batch)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("characterize")
    p.add_argument("kind")
    p.add_argument("seed", type=int)
    p.add_argument("arm")
    sub.add_parser("public").add_argument("lane", type=int)
    p = sub.add_parser("infer")
    for name in ("weight", "sha", "windows", "output"):
        p.add_argument(name)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=16)
    args = vars(parser.parse_args())
    cmd = args.pop("cmd")
    if cmd == "characterize":
        characterize(Endpoint(**args))
    elif cmd == "public":
        worker(**args)
    else:
        infer(**args)
