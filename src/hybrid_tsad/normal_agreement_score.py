"""Cache only adaptation windows; stream held-out points into scalar score banks."""

import sys
import time
from pathlib import Path
import numpy as np
import torch
from .normal_agreement_target import (
    OUT,
    model,
    roles,
    mask_for,
    local_fields,
    local_reconstruction,
    moments,
    endpoint,
    read,
    dump,
    sha,
)
from .timeradar_history_smd import array_hash
from .normal_agreement_adapt import adapt

BATCH = 12
AUX = ("Z", "V", "tf", "relation", "raw", "mismatch")


class Extractor:
    def __init__(self, w, task, state, x, origin):
        self.net, self.parent = model(w, state)
        self.cfg = read(w / OUT / state / "condition.json")
        self.raw = read(w / OUT / "full/raw.json") if state == "full" else None
        self.initial = state == "initial"
        self.exact_context = task == "SWAT"
        self.x = torch.as_tensor(x, device="cuda")
        self.origin = origin
        self.mask = mask_for(x.shape[-1])
        self.offset = torch.arange(-611, 1, device="cuda")

    @torch.inference_mode()
    def extract(self, keys):
        seq = self.x[
            torch.as_tensor(keys - self.origin, device="cuda")[:, None] + self.offset
        ]
        mu, var = local_reconstruction(
            self.net, seq, self.mask, self.initial, self.exact_context
        )
        f, raw = local_fields(seq, mu, var)
        g = moments(f, self.cfg)
        if self.initial:
            return g, None
        theta = f.new_tensor([0, *self.cfg["beta"]])
        z = (f - f.new_tensor(self.cfg["mu"])) / f.new_tensor(self.cfg["sd"])
        t = z[..., :2]
        r = z[..., 2]
        tf = ((t @ f.new_tensor(self.cfg["tf_precision"])) * t).sum(-1).mean(1).amax(
            -1
        ) / 2
        mis = (r - t.roll(1, 2) @ theta[1:]).square().mean(1).amax(-1) / self.cfg[
            "variance"
        ]
        raw_score = endpoint(
            moments(raw, self.raw),
            f.new_tensor([0, *self.raw["beta"]]),
            self.raw["variance"],
        )
        aux = torch.stack(
            (
                endpoint(g, theta, self.cfg["variance"]),
                var[:, -1].mean(-1),
                tf,
                r.square().mean(1).amax(-1),
                raw_score,
                mis,
            ),
            1,
        )
        return g, aux


def training_keys(state, u, f):
    arrays = [u.ravel()] if state == "full" else []
    if f:
        arrays.extend(f[k].ravel() for k in ("positive", "negative", "copy"))
    return np.unique(np.concatenate(arrays))


def within(w, d, state, stage, part=0, parts=1):
    start = time.monotonic()
    x, origin, pub, query, u, f = roles(w, d)
    if state == "initial" and f is None:
        raise ValueError("No eligible support")
    path = w / OUT / "targets" / d / state
    path.mkdir(exist_ok=True, parents=True)
    keys = training_keys(state, u, f)
    cfg = read(w / OUT / state / "condition.json")
    modes = (["U"] if state == "full" else []) + (
        (["F", "normal"] if state == "full" else ["F"]) if f else []
    )
    if stage == "adapt":
        g = torch.from_numpy(np.load(path / "train.npy", mmap_mode="c"))
        identity = read(path / "train.json")
        assert identity["keys"] == array_hash(keys) and identity["gram"] == sha(
            path / "train.npy"
        )
        with np.load(w / OUT / state / "replay.npz") as rep:
            gram, plan = torch.from_numpy(rep["gram"]), rep["plan"]
        for m in modes:
            result = adapt(g, keys, u, f, cfg, gram, plan, m)
            dump(
                path / (m + ".json"),
                dict(
                    **result,
                    mode=m,
                    condition=sha(w / OUT / state / "condition.json"),
                    replay=sha(w / OUT / state / "replay.npz"),
                    training=sha(path / "train.json"),
                ),
            )
        print("adapt", d, state, modes, time.monotonic() - start, flush=True)
        return
    extract = Extractor(w, d, state, x, origin)
    if stage == "train":
        gram = np.lib.format.open_memmap(
            path / "train.npy",
            mode="w+",
            dtype=np.float64,
            shape=(len(keys), x.shape[-1], 4, 4),
        )
        aux = np.empty((len(keys), len(AUX))) if state == "full" else None
        for i in range(0, len(keys), BATCH):
            g, a = extract.extract(keys[i : i + BATCH])
            gram[i : i + BATCH] = g.cpu().numpy()
            if aux is not None:
                aux[i : i + BATCH] = a.cpu().numpy()
        gram.flush()
        if aux is not None:
            np.save(path / "aux.npy", aux)
        dump(
            path / "train.json",
            dict(
                task=d,
                state=state,
                parent=extract.parent,
                input=array_hash(x),
                keys=array_hash(keys),
                public=pub,
                query=query,
                u_plan=array_hash(u),
                support={k: array_hash(v) for k, v in f.items()} if f else None,
                gram=sha(path / "train.npy"),
                windows=len(keys),
                seconds=time.monotonic() - start,
                peak=torch.cuda.max_memory_allocated(),
            ),
        )
        return
    # Each registered model is sealed before scoring its isolated suffix.
    weights = {
        m: torch.tensor(
            read(path / (m + ".json"))["theta"], dtype=torch.float64, device="cuda"
        )
        for m in modes
    }
    cached = np.load(path / "train.npy", mmap_mode="r")
    aux_cache = np.load(path / "aux.npy", mmap_mode="r") if state == "full" else None
    bounds = pub if state == "full" else query
    lo, hi = tuple(bounds)
    all_ids = np.arange(
        lo + (hi - lo) * part // parts,
        lo + (hi - lo) * (part + 1) // parts,
        dtype=np.int64,
    )
    names = list(AUX) if state == "full" else []
    result = {m: np.empty(len(all_ids), np.float64) for m in names + modes}
    where = np.searchsorted(keys, all_ids)
    reuse = keys[where.clip(0, len(keys) - 1)] == all_ids
    for pre in (True, False):
        positions = np.flatnonzero(reuse == pre)
        stride = 512 if pre else BATCH
        for i in range(0, len(positions), stride):
            pp = positions[i : i + stride]
            if pre:
                g = torch.from_numpy(cached[where[pp]]).cuda()
                a = aux_cache[where[pp]] if aux_cache is not None else None
            else:
                g, a = extract.extract(all_ids[pp])
                if a is not None:
                    a = a.cpu().numpy()
            for j, m in enumerate(names):
                result[m][pp] = a[:, j]
            for m, v in weights.items():
                result[m][pp] = endpoint(g, v, cfg["variance"]).cpu().numpy()
    query_mask = (all_ids >= query[0]) & (all_ids < query[1])
    assert all(np.isfinite(v).all() for v in result.values())
    shard = path / f"bank_{part:03d}.npz"
    np.savez_compressed(
        shard,
        index=all_ids,
        query_index=all_ids[query_mask],
        **{m: v if m in names else v[query_mask] for m, v in result.items()},
    )
    dump(
        shard.with_suffix(".json"),
        dict(
            task=d,
            state=state,
            parent=extract.parent,
            input=array_hash(x),
            part=part,
            parts=parts,
            public=pub,
            query=query,
            points=len(all_ids),
            reused=int(reuse.sum()),
            new_forwards=int((~reuse).sum()),
            bank=sha(shard),
            condition=sha(w / OUT / state / "condition.json"),
            weights={m: sha(path / (m + ".json")) for m in modes},
            seconds=time.monotonic() - start,
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    within(Path.cwd(), *sys.argv[1:4], *map(int, sys.argv[4:]))
