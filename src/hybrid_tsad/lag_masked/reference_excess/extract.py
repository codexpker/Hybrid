"""One pass per distinct input window. No target labels or synthetic roles enter feature()."""

import sys
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..conditional_validity import common as cv
from ..relation_evidence import BS
from .common import (
    OUT,
    FIELDS,
    SHARD,
    NAMES,
    BANK,
    subjects,
    config,
    weights,
    cut,
    iqr,
    hash_array,
    write,
    table,
    describe,
)
from .score import feature, reduce_views, combined, relation, infer

# One 21-float record for each (window,view,receiver); includes unweighted signed/positive terms.
SLICES = {name: slice(i * 4, i * 4 + 4) for i, name in enumerate(NAMES)}


def split(packed):
    return {name: packed[..., sl] for name, sl in SLICES.items()}


def saved(name):
    p = FIELDS / (name + ".npy")
    meta = cv.read(p.with_suffix(".json"))
    if cv.digest(p) != meta["local_sha"]:
        raise ValueError(name)
    u = FIELDS / (name + "_u.npy")
    if cv.digest(u) != meta["system_sha"]:
        raise ValueError(name)
    return np.load(p, mmap_mode="r"), np.load(u)


@torch.inference_mode()
def extract(name, get, a, b, bs, reference=None):
    """Save local statistics and both system vectors in original precision."""
    path = FIELDS / f"{name}.npy"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        pack, u = saved(name)
        assert len(pack) == len(u) == b - a
        return u, cv.read(receipt)
    start = time.perf_counter()
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    parts = []
    for i in range(a, b, bs):
        z = get(np.arange(i, min(b, i + bs)))
        trace = {}
        u = feature(z, trace)
        old = reduce_views(trace["old"])[1]
        if i == a:
            from ..relation_evidence import feature as original

            check = {}
            replay = original(z, trace=check)
            assert torch.equal(check["candidate"], trace["edge"])
            torch.testing.assert_close(
                check["views"], trace["old"], rtol=1.0e-6, atol=1.0e-6
            )
            torch.testing.assert_close(old, replay)
        local = torch.cat([trace[k] for k in NAMES], -1).cpu().numpy()
        assert np.isfinite(local).all()
        v = split(local)
        assert (v["new"] >= 0).all() and (v["new"] <= v["old"] + 1e-6).all()
        if i == a:
            mmap = np.lib.format.open_memmap(
                tmp, mode="w+", shape=(b - a, *local.shape[1:]), dtype=local.dtype
            )
        mmap[i - a : i - a + len(z)] = local
        parts.append(torch.stack([old, u], 1).cpu().numpy())
    del mmap
    u = np.concatenate(parts)
    assert np.isfinite(u).all() and (u[:, 1] <= u[:, 0] + 1e-6).all()
    err = None if reference is None else cv.close(u[:, 0], reference, 2e-5)
    os.replace(tmp, path)
    sys_path = FIELDS / (name + "_u.npy")
    np.save(sys_path, u)
    meta = dict(
        name=name,
        start=int(a),
        stop=int(b),
        channels=int(z.shape[-1]),
        old_max_error=err,
        local_sha=cv.digest(path),
        system_sha=cv.digest(sys_path),
        seconds=time.perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    write(receipt, meta)
    print(name, b - a, "max error", err, round(meta["seconds"], 2), flush=True)
    return u, meta


def startup():
    assert cv.read(OUT / "registered.json")["manifest"] == cv.digest(
        OUT / "tables" / "backgrounds.csv"
    )
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    FIELDS.mkdir(exist_ok=True, parents=True)


def model(seed):
    from ..generic_structure import get

    net, sha = get("real", "Time", seed, "G")
    assert net.cell == "C" and sha == cv.cfg(seed)["model"]
    net.eval()
    return net.requires_grad_(False)


@torch.inference_mode()
def fit(seed):
    from ..data import gather, Source
    from ..guided_real import source_blocks
    from ..correspondence_predict import predict

    startup()
    source = Source()
    plan, ph = source.schedule(seed, "adapt", 2000, 8)
    parent = cv.cfg(seed)
    assert ph == parent["source_plan"]
    net = model(seed)
    data = []
    raw = []
    for d in (0, 1):
        name = f"fit{seed}_{d}"
        assert cv.index()[name]["plan"] == ph

        def get(ix):
            return torch.as_tensor(
                source.windows(
                    d, plan[f"id{d}"].ravel()[ix], plan[f"end{d}"].ravel()[ix]
                ),
                device="cuda",
            )

        u, meta = extract(name, get, 0, 16000, BS, cv.bank(name)[:, 0])
        data.append(u.reshape(2000, 8, 2, 4))
        raw.extend(
            predict(net, b)[:, 0].cpu().numpy() for b in get(np.arange(256)).split(32)
        )
    # T is computed once for the 512 exposures and the independent HAI calibration pool.
    raw = np.concatenate(raw)
    record, ends = list(source_blocks())[-1]
    assert len(ends) == 510
    if seed == cv.SEEDS[0]:
        extract("hai", lambda ix: gather(record, ends[ix]), 0, len(ends), 32)
    cal = gather(record, ends)
    trace = []
    score = []
    for b in cal.split(32):
        d = {}
        u = feature(b, d)
        trace.append(torch.stack([reduce_views(d["old"])[1], u], 1).cpu().numpy())
        score.append(predict(net, b)[:, 0].cpu().numpy())
    base = np.concatenate(score)
    hold = np.concatenate(trace)
    x = np.concatenate(data, 1)
    configs = []
    for j, method in enumerate(("Uniform", "Excess")):
        p = weights(raw, method, x[:, :, j])
        p.update(
            stage="GenericS",
            weights=[0.25] * 4,
            model=parent["model"],
            seed=seed,
            source_plan=ph,
            threshold=float(cut(combined(base, hold[:, j], p))),
            threshold_time=float(cut(base)),
            fit_time_hash=hash_array(raw),
            holdout_hash=hash_array(hold),
            holdout_n=len(base),
        )
        configs.append(p)
    prev, candidate = configs
    cv.close(prev["scale"], parent["scale"], 1e-7)
    cv.close(prev["k"], parent["k"], 2e-5)
    cv.close(prev["threshold"], parent["thresholds"]["uniform"], 2e-5)
    cv.close(prev["threshold_time"], parent["thresholds"]["base"], 2e-5)
    # The standalone pipeline must give the same complete new score.
    z = infer(net, candidate, cal[:32])
    cv.close(z["Excess"].cpu(), combined(base[:32], hold[:32, 1], candidate), 2e-5)
    for meta in configs:
        write(
            OUT
            / "config"
            / (
                str(seed) + ("_parent" if meta["method"] == "Uniform" else "") + ".json"
            ),
            meta,
        )
    cv.archive(BANK / f"source_{seed}.npz", base=base, hold=hold, raw=raw, ends=ends)
    print("Calibrated", seed, flush=True)


def fit_summary():
    rows = []
    for seed in cv.SEEDS:
        fit = np.concatenate(
            [saved(f"fit{seed}_{d}")[1].reshape(2000, 8, 2, 4) for d in (0, 1)], 1
        )
        with np.load(BANK / f"source_{seed}.npz") as f:
            hold = f["hold"]
            cv.close(saved("hai")[1], hold, 1e-6)
            base = f["base"]
        for j, p in enumerate(
            (cv.read(OUT / "config" / f"{seed}_parent.json"), config(seed))
        ):
            r = relation(fit[:32, :, j], p)
            for i, c in enumerate(cv.COMP):
                v = fit[:, :, j, i]
                rows.append(
                    dict(
                        seed=seed,
                        method=p["method"],
                        component=c,
                        q75=p["q75"][i],
                        q=p["scale"][i],
                        floor=p["floor"][i],
                        fit_system_zero=(v == 0).mean(),
                        relation_zero=(r == 0).mean(),
                        iqr_T=p["iqr_time"],
                        iqr_R=p["iqr_branch"],
                        k=p["k"],
                        coefficient=p["k"] / 4 / p["scale"][i],
                        scaled_iqr=iqr(p["k"] * r),
                        calibration_n=len(base),
                        cal_add_q99=np.quantile(p["k"] * relation(hold[:, j], p), 0.99),
                        threshold=p["threshold"],
                        threshold_T=p["threshold_time"],
                        fpr_cal=(combined(base, hold[:, j], p) > p["threshold"]).mean(),
                        k_multiplier=p["k"] / cv.cfg(seed)["k"],
                    )
                )
    table("scales", rows)
    write(
        OUT / "locked.json",
        dict(
            thresholds=[describe(OUT / "config" / f"{s}.json") for s in cv.SEEDS],
            implementation=cv.digest(Path(__file__).with_name("score.py")),
            input_sha=cv.digest(OUT / "registered.json"),
        ),
    )
    print("Locked source scales, no target scores used.")


def locked():
    d = cv.read(OUT / "locked.json")
    assert d["input_sha"] == cv.digest(OUT / "registered.json")
    assert d["implementation"] == cv.digest(Path(__file__).with_name("score.py"))
    for f in d["thresholds"]:
        assert f["sha256"] == cv.digest(OUT / f["file"])


def test_fields(i, n):
    from ..innovation_real import entries

    startup()
    locked()
    rows = []
    # Round robin over shards to split the long SWaT recording.
    all_parts = [b["file"] for t in subjects() for b in cv.entries(t)]
    owned = set(all_parts[i::n])
    for name, get, panels, key in entries("Z"):
        for item in cv.entries(name):
            s = item["file"]
            if s not in owned:
                continue
            assert item["input"] == key and item["panels"] == panels
            _, meta = extract(s, get, item["start"], item["stop"], BS, cv.bank(s))
            rows.append(meta)
    assert owned == {r["name"] for r in rows}
    table(f"fields_{i}", rows, SHARD)


def synth_fields(i, n):
    startup()
    locked()
    rows = []
    inputs = pd.read_csv(OUT / "tables" / "backgrounds.csv")
    for tag in inputs.itertuples():
        if tag.stratum % n != i:
            continue
        name = f"{tag.batch}_{tag.stratum}"
        f = OUT / "inputs" / (name + ".npz")
        assert cv.digest(f) == tag.bank
        with np.load(f) as bank:
            x = bank["x"].reshape(-1, 192, 8)
        _, meta = extract(
            name, lambda ix: torch.as_tensor(x[ix], device="cuda"), 0, len(x), 128
        )
        rows.append(meta)
    table(f"synthetic_fields_{i}", rows, SHARD)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fit":
        fit(int(sys.argv[2]))
    elif mode == "lock":
        fit_summary()
    elif mode == "test":
        test_fields(*map(int, sys.argv[2:]))
    elif mode == "synth":
        synth_fields(*map(int, sys.argv[2:]))
    else:
        raise ValueError(mode)
