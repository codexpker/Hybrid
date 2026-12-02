"""Fixed three-group evaluation. Public and suffix scores share extraction, never fitting."""

import json
import time
import sys
import fcntl
import zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .anchored_model import parent, OUT, physical_energy
from .anchored_cross import packed
from .reference_score import local, pool
from .anchored_adapt import (
    start,
    collect,
    calibration,
    tref,
    replay,
    adapt,
)
from .train import ROOT, write, digest
from .revision_metrics import measure


def evaluate(path, inp, arm, seed, init, do_adapt):
    tic = time.monotonic()
    meta = json.loads((inp / "identity.json").read_text())
    m, sha = parent(arm, seed, init=init)
    origin = start(m)
    cal = calibration(arm, seed, init)
    ref = tref(cal)
    x = torch.as_tensor(np.load(inp / "numeric.npy"), device="cuda")

    def features(ends):
        return collect(
            m,
            x[
                torch.as_tensor(ends, device=x.device)[:, None]
                - meta["origin"]
                + torch.arange(-71, 1, device=x.device)
            ],
        )

    w = {"Z": origin}
    training = 0
    if do_adapt:
        ta = time.monotonic()
        plan = dict(np.load(inp / "plan.npz"))
        keys = [k for k in plan if k != "weights"]
        ids = np.unique(np.concatenate([plan[k].ravel() for k in keys]))
        f = torch.cat([features(ids[i : i + 256]) for i in range(0, len(ids), 256)])
        for k in keys:
            plan[k] = np.searchsorted(ids, plan[k])
        methods = ["ordinary", "replay", "U"] if init != "random" else ["U"]
        if meta["eligible"]:
            methods += ["F", "normal_support"] if init != "random" else ["F"]
        for method in methods:
            w[method] = adapt(f, plan, replay(arm, seed, init), method, origin, ref)
        del f
        training = time.monotonic() - ta
    bank = physical_scores(x, m, meta, cal, w)
    np.savez_compressed(path / "scores.npz", **bank)
    write(
        path / "receipt.json",
        dict(
            task=inp.name,
            variant=arm if init == "fresh" else "random",
            seed=seed,
            parent=sha,
            input=meta,
            bank=digest(path / "scores.npz"),
            ref=cal,
            seconds=time.monotonic() - tic,
            score_arithmetic="reference_exact",
            training_seconds=training,
            params={k: v.tolist() for k, v in w.items()},
        ),
    )


def physical_scores(x, m, meta, cal, w):
    p = meta["panels"]
    lo = min(a for a, b in p.values())
    hi = max(b for a, b in p.values())
    bank = {}
    with torch.no_grad():
        for a in range(lo, hi, 256):
            b = min(a + 256, hi)
            window = x[
                torch.arange(a, b, device=x.device)[:, None]
                - meta["origin"]
                + torch.arange(-71, 1, device=x.device)
            ]
            f = m.fields(window)
            truth = window[:, 64:].transpose(1, 2)
            for k, pars in w.items():
                slices = {
                    panel: (max(a, i), min(b, j))
                    for panel, (i, j) in p.items()
                    if (panel == "query" or k == "Z") and max(a, i) < min(b, j)
                }
                if slices:
                    mu = m.mean(f, pars)
                    q = physical_energy(truth - mu, f[7], f[8])
                    values = pool(local(packed(q, f[9]), cal))
                    for panel, (i, j) in slices.items():
                        bank.setdefault(k + "_" + panel, []).append(
                            values[i - a : j - a]
                        )
    bank = {k: np.concatenate(a) for k, a in bank.items()}
    for k, value in bank.items():
        i, j = p[k.rsplit("_", 1)[1]]
        assert len(value) == j - i and np.isfinite(value).all()
    return bank


def finalize_shard(shard):
    """Finish direct physical readout of already fitted jobs; target training is never repeated."""
    for p in sorted((OUT / "banks").glob("*/*/receipt.json")):
        j = json.loads(p.read_text())
        if j["variant"] == "cross" or j.get("score_arithmetic") == "reference_exact":
            continue
        # Deterministic disjoint task shards; run after the fitting workers finish.
        if zlib.crc32((j["task"] + p.parent.name).encode()) % 4 != shard:
            continue
        tic = time.monotonic()
        arm = j["variant"]
        arm, init = ("endpoint", "random") if arm == "random" else (arm, "fresh")
        m, sha = parent(arm, j["seed"], init=init)
        assert sha == j["parent"]
        x = torch.as_tensor(
            np.load(ROOT / "inputs" / j["task"] / "numeric.npy"), device="cuda"
        )
        w = {k: torch.as_tensor(v, device="cuda") for k, v in j["params"].items()}
        bank = physical_scores(x, m, j["input"], j["ref"], w)
        with np.load(p.with_name("scores.npz")) as old:
            assert set(old.files) == set(bank)
            j["cache_direct_max_score_diff"] = max(
                float(abs(old[k] - v).max()) for k, v in bank.items()
            )
        tmp = p.with_name("physical.npz")
        np.savez_compressed(tmp, **bank)
        tmp.replace(p.with_name("scores.npz"))
        p.with_name("metrics.csv").unlink(missing_ok=True)
        j.update(
            bank=digest(p.with_name("scores.npz")),
            score_arithmetic="reference_exact",
            final_score_seconds=j.get("final_score_seconds", 0)
            + time.monotonic()
            - tic,
        )
        write(p, j)


def worker(seed, arm, init):
    for inp in sorted((ROOT / "inputs").iterdir()):
        path = OUT / "banks" / inp.name / f"{arm}_{seed}_{init}"
        path.mkdir(parents=True, exist_ok=True)
        with (path / "lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not (path / "receipt.json").exists():
                evaluate(path, inp, arm, seed, init, arm == "endpoint")
                print(inp.name, arm, seed, init, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "reference_exact":
        finalize_shard(int(sys.argv[2]))
    elif sys.argv[1] == "metrics":
        with ProcessPoolExecutor(8) as p:
            paths = sorted((OUT / "banks").glob("*/*/receipt.json"))
            ready = [
                r
                for r in paths
                if r.parent.name == "crossover"
                or json.loads(r.read_text()).get("score_arithmetic")
                == "reference_exact"
            ]
            list(p.map(measure, ready))
    else:
        for spec in sys.argv[1:]:
            a, s, i = spec.split(":")
            worker(int(s), a, i)
