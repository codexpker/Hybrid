"""One mixed endpoint per domain and seed. No label access."""

from pathlib import Path
from hashlib import sha256
import sys
import json
import shutil
import numpy as np
import torch
from . import generic_structure as prev, correspondence_train as tr
from .data import tasks, digest, write, INPUT
from .innovation_train import load

ROOT = Path("results/lag_masked_time_adapt_v1")
SEEDS = prev.SEEDS
DOMAINS = ("PSM", "SMD")
JOBS = [(d, s) for s in SEEDS for d in DOMAINS]
read = prev.read


def paths(domain, seed):
    return ROOT / domain / str(seed)


def old(seed):
    return prev.folder("real", "Time", seed)


def ck(domain, seed, stage):
    if stage == "U":
        return paths(domain, seed) / "GenericU/final.pt"
    assert stage in ("Z", "S")
    return prev.location("real", "Time", seed, "Z" if stage == "Z" else "G")


def members(domain):
    assert domain in DOMAINS
    a = ["PSM"] if domain == "PSM" else [s for s in tasks() if s.startswith("machine-")]
    assert len(a) == (1 if domain == "PSM" else 28)
    return a


class Pool:
    def __init__(self, domain):
        self.names = members(domain)
        self.records = []
        self.details = {}
        # Cycle through one fixed permutation. Each 16-slot step uses distinct devices.
        code = np.arange(32000).reshape(2000, 16) % len(self.names)
        perm = np.random.default_rng(240015).permutation(len(self.names))
        self.ids = perm[code]
        self.ends = np.zeros_like(code)
        for j, t in enumerate(self.names):
            a = INPUT / t
            info = read(a / "identity.json")
            assert (
                digest(a / "numeric.npy") == info["numeric"]
                and digest(a / "plan.npz") == info["plan"]
            )
            x = np.load(a / "numeric.npy", mmap_mode="r")
            u = np.load(a / "plan.npz")["u"]
            assert (
                u.shape == (2000, 16)
                and u.min() - 191 >= info["origin"]
                and u.max() < info["panels"]["query"][0] - 191
            )
            assert len(x) > u.max() - info["origin"]
            self.records.append(x)
            self.ends[self.ids == j] = u[self.ids == j]
            self.details[t] = dict(
                origin=info["origin"],
                numeric=info["numeric"],
                plan=info["plan"],
                query=info["panels"]["query"],
                count=int((self.ids == j).sum()),
                lo=int(u.min()),
                hi=int(u.max()),
            )
        self.plan = {"u": np.arange(32000).reshape(2000, 16)}
        self.identity = dict(
            plan=info["plan"]
            if domain == "PSM"
            else sha256(
                json.dumps(self.details, sort_keys=True).encode()
                + self.ids.tobytes()
                + self.ends.tobytes()
            ).hexdigest()
        )

    def get(self, idx):
        return self.batch(self.ids.ravel()[idx], self.ends.ravel()[idx])

    def batch(self, ids, ends):
        w = []
        for j, b in zip(ids, ends):
            e = int(b) - self.details[self.names[j]]["origin"]
            w.append(self.records[j][e - 191 : e + 1])
        return torch.as_tensor(np.stack(w), device="cuda", dtype=torch.float32)


def init(seed):
    prev.inputs()
    tr.E.configure(44000 + seed)
    model, h = prev.get("real", "Time", seed, "Z")
    _, s = prev.get("real", "Time", seed, "G")
    meta = read(ck("PSM", seed, "S").with_name("done.json"))
    cfg = old(seed) / "real/fixed.json"
    assert (
        meta["parent"] == h
        and meta["checkpoint"] == s
        and meta["config"] == digest(cfg)
    )
    assert meta["weight"] == read(cfg)["weight"]["Generic"] and meta["target"] is None
    assert meta["plan"] == tr.Source().schedule(seed, "adapt", 2000, 8)[1]
    assert meta["pairs"] == [digest(tr.ROOT / "real" / f"fit{j}.npz") for j in range(2)]
    assert model.cell == "C"
    return model, h


def run(domain, seed):
    torch.set_num_threads(1)
    z, h = init(seed)
    a = paths(domain, seed)
    a.mkdir(exist_ok=True, parents=True)
    pool = Pool(domain)
    config = a / "real/fixed.json"
    config.parent.mkdir(exist_ok=True)
    shutil.copyfile(old(seed) / "real/fixed.json", config)
    np.savez(a / "schedule.npz", device=pool.ids, end=pool.ends)
    write(
        a / "input.json",
        dict(
            domain=domain,
            seed=seed,
            source=h,
            devices=pool.details,
            order=pool.names,
            plan=pool.identity["plan"],
            schedule=digest(a / "schedule.npz"),
        ),
    )
    print("verified", domain, seed, h, pool.identity, flush=True)
    tr.run(
        "GenericU",
        seed,
        a,
        init=lambda *args: (z, h),
        mixed=pool,
        snapshots=(100, 1000, 1995),
    )
    meta = read(ck(domain, seed, "U").with_name("done.json"))
    src = read(ck(domain, seed, "S").with_name("done.json"))
    assert all(
        meta[k] == src[k]
        for k in ["seed", "scale", "weight", "plan", "parent", "config", "pairs"]
    )
    assert meta["target"] == pool.identity["plan"]
    model, state = load(ck(domain, seed, "U"))
    assert (
        state["step"] == 2000
        and model.cell == "C"
        and meta["checkpoint"] == digest(ck(domain, seed, "U"))
    )
    first = [
        readline.read_text().splitlines()[0]
        for readline in (ck(domain, seed, i).with_name("curve.jsonl") for i in "SU")
    ]
    for k in ("source0", "source1", "aux"):
        np.testing.assert_allclose(
            json.loads(first[0])[k], json.loads(first[1])[k], rtol=1e-5, atol=1e-6
        )
    write(a / "verified.json", meta)
    print("verified end", domain, seed, flush=True)


if __name__ == "__main__":
    for index in sys.argv[1:]:
        run(*JOBS[int(index)])
