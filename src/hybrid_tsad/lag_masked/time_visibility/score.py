"""One endpoint per 192-sample footprint. Simultaneous and sequential definitions."""

import sys
import os
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from torch.nn import functional as F
from .. import correspondence_predict as fast
from ..time_generic_attribution.design import digest, info
from ..model import restore_read_range, evaluation_masks, LAGS

from .path import opened, peer_stream, split_bias

ROOT = Path(os.environ.get("TV_OUT", "results/lag_masked_time_visibility_v1"))


@dataclass(frozen=True)
class Case:
    seed: int
    arm: str
    kind: str = "real"
    rep = "Time"
    new = True

    @property
    def objective(self):
        return self.arm

    @property
    def trained(self):
        return self.arm in ("Reverse", "Candidate")

    @property
    def full(self):
        return self.arm in ("Frozen", "Candidate")

    @property
    def endpoint(self):
        from ..balanced_interaction.score import Endpoint

        return (
            ROOT / "train" / self.kind / str(self.seed) / "final.pt"
            if self.trained
            else Endpoint(self.kind, self.seed, "Normal").endpoint
        )

    @property
    def work(self):
        return ROOT / "public" / str(self.seed) / self.arm

    @property
    def tag(self):
        return f"{self.kind}_{self.seed}_{self.arm}"

    @property
    def banks(self):
        return self.work / "banks" / self.tag

    def net(self):
        from ..innovation_train import load

        key = digest(self.endpoint)
        assert info(self.endpoint.with_name("done.json"))["checkpoint"] == key
        m, ck = load(self.endpoint)
        assert ck["seed"] == self.seed and ck["step"] == 2000 and m.cell == "C"
        assert (ck.get("peer_information") == "complete") == self.trained
        return m, key


def reduce(x, score, own, joint):
    o = x[:, -1] - own.mean(0)
    j = x[:, -1] - joint.mean(0)
    absolute = (x[None, :, -1] - joint).abs().mean((0, 2))
    s = score.mean(0)
    return torch.stack(
        [
            s,
            o.abs().mean(1),
            j.abs().mean(1),
            o.square().mean(1),
            j.square().mean(1),
            absolute,
            s - absolute,
        ],
        1,
    )


def exact(m, x, masks, full):
    peer = peer_stream(m, x) if full else None
    rows = []
    for h in masks:
        z = h.expand(len(x), -1, -1)
        if full:
            # Own is identical for either information setting at fixed weights.
            a = opened(m, x, z, peer=peer)
            rows.append(
                (a["score"], fast.full(m, x, z)[1], a["reconstruction"][:, :, -1, -1])
            )
        else:
            rows.append(fast.full(m, x, z))
    return reduce(x, *[torch.stack(r) for r in zip(*rows)])


def cache_last(m, x):
    # Zero-order basis is retained rather than approximated by an identity.
    r = m.read
    b, _, c = x.shape
    y = x.mT
    h = m.encoder(
        y.unflatten(-1, (12, 16)), output_hidden_states=False
    ).last_hidden_state[:, :, -1]
    full = y - r.history(y, torch.ones_like(y, dtype=torch.bool))
    kernel = torch.einsum("if,jf->ij", r.basis, r.basis)
    idx = r.index[-1]
    zr = torch.einsum("bclt,ft->bclf", full[:, :, idx], kernel).unflatten(-1, (4, 4))
    coef = torch.cat((zr, torch.zeros_like(zr)), -1).permute(0, 3, 1, 2, 4)
    lag = (
        (idx[0, 0] - idx[:, 0])
        .float()
        .div(32)[None, None, None, :, None]
        .expand(b, 4, c, -1, -1)
    )
    token = torch.cat(
        (
            coef,
            x.new_ones((b, 4, c, len(LAGS), 16)),
            lag,
            h[:, None, :, None].expand(-1, 4, -1, len(LAGS), -1),
        ),
        -1,
    ).flatten(2, 3)
    ids = torch.arange(c, device=x.device)
    forbid = ids[:, None] == ids.repeat_interleave(len(LAGS))[None, :]
    return full, r.key(token) + r.band[None, :, None, :], r.value(token), forbid


def last_patch(m, x, mask, cache, *, with_own=False):
    # One masked receiver stream per group suffices because each encoder is univariate.
    full, key, val, forbid = cache
    r = m.read
    hmask = torch.where(mask[..., -1:], mask, ~mask)
    y = x.mT.unflatten(-1, (12, 16)).masked_fill(hmask[..., None], 0)
    h = m.encoder(y, output_hidden_states=False).last_hidden_state[:, :, -1]
    valid = (~hmask).repeat_interleave(16, -1)
    y = y.flatten(-2)
    p = r.history(y, valid)
    bias = split_bias(r, (y - p) * valid, valid, full).masked_fill(forbid, -torch.inf)
    q = r.query(h)[:, None] + r.band[None, :, None, :]
    v = F.scaled_dot_product_attention(q, key, val, attn_mask=bias[:, None])
    delta = r.output(
        (v.transpose(1, 2) * r.band_weight(h).softmax(-1)[..., None]).flatten(-2)
    )
    pred = p[..., -16:] + m.head(restore_read_range(h, delta))
    if not with_own:
        return pred
    return pred, p[..., -1] + m.head(h)[..., -1]


def last(m, x, mask, cache):
    pred, own = last_patch(m, x, mask, cache, with_own=True)
    obs = x.mT[..., -16:]
    emb = m.encoder.patch_embedding
    cos = F.cosine_similarity(emb(obs), emb(pred), dim=-1, eps=1e-8)
    return (
        ((obs[..., -1] - pred[..., -1]).abs() + (1 - cos)).mean(1),
        own,
        pred[..., -1],
    )


def evidence(m, x, masks, full):
    if not full:
        vals = [fast.forward(m, x, h.expand(len(x), -1, -1)) for h in masks]
        return reduce(x, *[torch.stack(r) for r in zip(*vals)])
    cache = cache_last(m, x)
    vals = [last(m, x, h.expand(len(x), -1, -1), cache) for h in masks]
    return reduce(x, *[torch.stack(r) for r in zip(*vals)])


class Graph:
    def __init__(self, m, c, full, n=96):
        self.n = n
        self.m = m
        self.full = full
        self.x = torch.zeros((n, 192, c), device="cuda")
        self.masks = evaluation_masks(c, "cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                evidence(m, self.x, self.masks, full)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.result = evidence(m, self.x, self.masks, full)

    def check(self):
        out = exact(self.m, self.x[:6], self.masks, self.full)
        return fast.validate(self.result[:6], out)


@torch.no_grad()
def holdout(c, m, sha):
    from ..time_generic_attribution import score as old

    from ..data import gather
    from ..guided_real import source_blocks
    from ..correspondence_data import batches

    path = c.work / "holdout" / (c.tag + ".npz")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.with_suffix(".json").exists():
        return
    begin = monotonic()
    data = {}
    for d, name in enumerate(("TEP", "HAI")):
        risks = []
        scores = []
        for clean, _, _ in batches("real", "select", d, 8):
            x = torch.as_tensor(clean, device="cuda").flatten(0, 1)
            peer = peer_stream(m, x) if c.full else None
            masks = evaluation_masks(x.size(-1), "cuda")
            outs = [
                opened(m, x, z, peer=peer) if c.full else m(x, z, loss=False)
                for z in (h.expand(len(x), -1, -1) for h in masks)
            ]
            risks.append(
                torch.stack(
                    [
                        (v["reconstruction"].flatten(-2) - x.mT).square().mean((1, 2))
                        for v in outs
                    ]
                ).mean(0)
            )
            scores.append(torch.stack([v["score"] for v in outs]).mean(0))
        data[name + "_mse"] = torch.cat(risks).cpu().numpy()
        data[name] = torch.cat(scores).cpu().numpy()
    src, ends = list(source_blocks())[-1]
    xx = gather(src, ends[:2])
    masks = evaluation_masks(xx.size(-1), "cuda")
    vals = []
    for i in range(0, len(ends), 16):
        x = gather(src, ends[i : i + 16])
        a = evidence(m, x, masks, c.full)
        if i == 0:
            fast.validate(a, exact(m, x, masks, c.full))
        vals.append(a[:, :3])
    data["normal"] = torch.cat(vals).cpu().numpy()
    assert data["normal"].shape == (510, 3)
    old.publish(path, dict(model=sha, seconds=monotonic() - begin), **data)
    print(c.tag, "source", flush=True)


@torch.no_grad()
def chunk(c, sha, task, get, panels, identity, part, parts, scorer, path):
    from ..time_adapt_score import FIELDS
    from ..time_generic_attribution import score as old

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
            err = max(err, scorer.check())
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
    from ..innovation_real import entries
    from ..time_generic_attribution import score as old

    c.banks.mkdir(exist_ok=True, parents=True)
    net, sha = c.net()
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
                    scorer = Graph(net, w, c.full)
                    last = w
                chunk(c, sha, task, get, panels, identity, i, n, scorer, path)
            finally:
                lock.unlink()


NEW = ("Frozen", "Candidate", "Reverse")


def worker(lane, order=None):
    from time import sleep

    torch.set_num_threads(1)
    if order is None:
        order = [Case(s, a) for a in NEW for s in (2025, 2026, 2027)]
    order = order[lane:] + order[:lane]
    while True:
        jobs = []
        for c in order:
            if not c.endpoint.with_name("done.json").exists():
                continue
            d = c.work / "holdout"
            d.mkdir(exist_ok=True, parents=True)
            claim = d / "worker.claim"
            if not (d / (c.tag + ".json")).exists():
                try:
                    claim.touch(exist_ok=False)
                except FileExistsError:
                    continue
                try:
                    holdout(c, *c.net())
                finally:
                    claim.unlink()
            n = (
                72
                - len(list(c.banks.glob("*.json")))
                - len(list(c.banks.glob("*.claim")))
            )
            if n > 0:
                jobs.append((n, c))
        if not jobs:
            if all(len(list(c.banks.glob("*.json"))) == 72 for c in order):
                return
            sleep(8)
        else:
            public(max(jobs, key=lambda x: x[0])[1])


@torch.no_grad()
def infer(
    checkpoint, sha, windows, destination, full=True, device="cpu", *, condition=None
):
    if digest(checkpoint) != sha:
        raise ValueError("Incorrect checkpoint")
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert (
        ck["step"] == 2000
        and ck["model_type"] == "innovation_C"
        and ck["objective"]
        == (
            "Normal"
            if condition is None
            else ("DN" if condition == "O-DN" else "Generic")
        )
    )
    if condition is not None:
        assert condition in ("M-G", "O-G", "O-DN") and ck["condition"] == condition
        assert (
            (condition in ("O-G", "O-DN"))
            == full
            == (ck["peer_information"] == "complete")
        )
    from ..innovation_model import Joint

    m = Joint("C")
    m.load_state_dict(ck["model"])
    m.to(device).eval()
    arr = np.load(windows, mmap_mode="r", allow_pickle=False)
    assert arr.ndim == 3 and arr.shape[1] == 192 and np.isfinite(arr).all()
    masks = evaluation_masks(arr.shape[-1], device)
    data = (
        torch.cat(
            [
                evidence(
                    m,
                    torch.tensor(arr[t : t + 16], device=device, dtype=torch.float32),
                    masks,
                    full,
                )
                for t in range(0, len(arr), 16)
            ]
        )
        .cpu()
        .numpy()
    )
    with Path(destination).open("xb") as f:
        np.savez(
            f,
            official=data[:, 0],
            own=data[:, 1],
            joint=data[:, 2],
            full=full,
            checkpoint=sha,
        )


if __name__ == "__main__":
    if sys.argv[1] == "infer":
        if len(sys.argv) != 8 or sys.argv[6] not in ("open", "masked"):
            raise SystemExit(
                "infer checkpoint SHA256 windows.npy output.npz open|masked cpu|cuda"
            )
        infer(*sys.argv[2:6], full=sys.argv[6] == "open", device=sys.argv[7])
    else:
        worker(int(sys.argv[1]))
