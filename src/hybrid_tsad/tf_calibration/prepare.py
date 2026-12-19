"""Verify old banks, estimate once on unedited slots, freeze all outputs without labels."""

import sys
import time
import numpy as np
import torch
from ..tf_pool.common import ROOT as V6, folder as old, write
from ..tf_pool.scores import ALL
from ..tf_mixed.common import ROOT as V7, folder, locked
from ..tf_mixed.cache import pieces
from ..lag_masked.time_adapt import Pool
from .core import (
    CFG,
    ROOT,
    YEARS,
    DOM,
    ARMS,
    U,
    parts,
    quant,
    fit,
    apply,
    tests,
    path,
    read,
    sha,
)


def register():
    tests()
    start = time.time()
    for k, v in CFG["refs"].items():
        assert sha(V7 / "release" / (k + ".json")) == v
    assert sha(V6 / "release/identity.json") == CFG["v6"]
    for root in (V6, V7):
        src = "tf_pool" if root == V6 else "tf_mixed"
        import hashlib
        from pathlib import Path

        for f, v in read(root / "release/identity.json")["source"].items():
            assert (
                hashlib.sha256(
                    (Path(__file__).parents[1] / src / f)
                    .read_bytes()
                    .replace(b"\r\n", b"\n")
                ).hexdigest()
                == v
            )
    prior = locked()
    assert sha(V7 / "lock.json") == CFG["refs"]["lock"]
    p = dict(np.load(V7 / "plans.npz"))
    assert p["valid"].sum() == prior["valid"] == CFG["slots"]
    devices = {}
    for d in DOM:
        pool = Pool(d)
        assert pool.identity["plan"] == prior["config"]["targets"][d]
        assert np.array_equal(p[d + "domain"], pool.ids.ravel()) and np.array_equal(
            p[d + "record"], pool.ids.ravel()
        )
        for j, t in enumerate(pool.names):
            a = prior["devices"][t]
            mask = (p[d + "domain"] == j) & p["valid"]
            e = p[d + "end"][mask] + a["origin"]
            assert np.array_equal(e, pool.ends.ravel()[mask])
            assert e.min() - 191 >= a["origin"] and e.max() < a["query"][0] - 191
            assert len(np.unique(e)) == a["unique"]
            devices[t] = dict(
                domain=d,
                id=j,
                count=len(e),
                unique=a["unique"],
                first=int(e.min() - 191),
                last=int(e.max()),
                start=a["query"][0],
                end=a["query"][1],
                gap=int(a["query"][0] - 192 - e.max()),
            )
        assert (
            sum(v["end"] - v["start"] for v in devices.values() if v["domain"] == d)
            == CFG["query"][d]
        )
    parent = read(V7 / "release/identity.json")
    for y in YEARS:
        h = parent["seeds"][str(y)]
        assert (
            sha(folder(y) / "sealed.json") == h["sealed"]
            and sha(folder(y) / "weights.json") == h["weights"]
        )
        assert sha(old(y) / "frozen.json") == h["parent"]
    ROOT.mkdir(parents=True, exist_ok=False)
    write(
        ROOT / "lock.json",
        dict(
            config=CFG,
            devices=devices,
            started=start,
            plans=prior["plans"],
            parents=parent["seeds"],
        ),
    )
    print("locked", len(devices))


def inputs(y, edit=False):
    base = folder(y)
    p = dict(np.load(V7 / "plans.npz"))
    lock = read(ROOT / "lock.json")
    assert sha(V7 / "plans.npz") == lock["plans"]
    assert sha(base / "weights.json") == lock["parents"][str(y)]["weights"]
    w = read(base / "weights.json")
    stamps = {q["name"]: q for q in w["caches"]}
    arrays = {
        d: np.full((2 if edit else 1, CFG["slots"], 3), np.nan) for d in [*DOM, "extra"]
    }
    for k, d, idx in pieces(y, p):
        f = base / k / "bank.npz"
        m = read(f.with_name("done.json"))
        assert (
            m == stamps[k]
            and m["sha"] == sha(f)
            and m["lock"] == CFG["refs"]["lock"]
            and m["network"] == w["network"]
        )
        with np.load(f) as data:
            if d is None:
                src = dict(data) if edit else data["select"]
            else:
                assert (
                    np.array_equal(idx, data["idx"])
                    and np.isnan(arrays[d][:, idx]).all()
                )
                arrays[d][:, idx] = data["values"][: len(arrays[d]), :, :3]
    for v in arrays.values():
        assert np.isfinite(v[:, p["valid"]]).all()
    return src, arrays, p, w


def calibrate(y, lock):
    sel, arrays, p, w = inputs(y)
    assert len(sel) == 511
    src = arrays["extra"][0, p["valid"]]
    pooled = {k: fit(v[0, p["valid"]], src) for k, v in arrays.items()}
    records = {}
    for t, info in lock["devices"].items():
        d = info["domain"]
        mask = p["valid"] & (p[d + "domain"] == info["id"])
        own = arrays[d][0, mask]
        local = pooled[d] if d == "PSM" else fit(own, src)
        source = pooled["extra"] if d == "PSM" else fit(arrays["extra"][0, mask], src)
        states = dict(zip(ARMS, [None, pooled["extra"], source, pooled[d], local]))
        for k in ["resetR", "resetC"]:
            states[k] = {
                q: [
                    (source if i == int(k == "resetC") else local)[q][i]
                    for i in range(2)
                ]
                for q in ("center", "width")
            }
        for k in ("S-pool", "U-pool"):
            states[k] = dict(states[k], n=len(src))
        for k in ("S-local", U):
            states[k] = dict(states[k], n=len(own))
        cut = {}
        for k in ARMS:
            if d == "PSM" and k.endswith("local"):
                cut[k] = cut[k.replace("local", "pool")]
            else:
                cut[k] = float(np.quantile(apply(sel, states[k]), 0.95))
        for k in ["Z", U]:
            cut[k + "_support"] = float(np.quantile(apply(own, states[k]), 0.95))
        assert abs(cut["Z"] - w["fits"]["Z"]["cut"]) < 1e-6
        med, width = quant(own[:, 0])
        records[t] = dict(**states, cut=cut, mono=[med, max(width, 1e-6)])
    return dict(
        seed=y, network=w["network"], records=records, lock=sha(ROOT / "lock.json")
    )


def controls(y, states):
    f = old(y) / "controlled.npz"
    assert (
        sha(old(y) / "controlled.json")
        == read(V6 / "release/identity.json")["seeds"][str(y)]["controlled"]
    )
    assert sha(f) == read(f.with_suffix(".json"))["sha"]
    w = read(old(y) / "heads.json")["weights"]["B2"][2:]
    data = np.load(f)
    out = {"labels": data["labels"]}
    for name in data.files:
        if name.startswith(("ideal", "labels")):
            continue
        a = data[name][..., 0]
        z, off, eo, ej = [
            a[ALL.index(t)] for t in ["B3", "B2", "back32.own", "back32.joint"]
        ]
        o, j = [
            (torch.from_numpy(v).cuda().asinh() * float(b)).cpu().numpy()
            for v, b in zip((eo, ej), w)
        ]
        for k, e in [("noOwn", o), ("noJoint", j)]:
            assert abs(off - a[ALL.index(k)] - e).max() < 1e-5
        x = np.stack([z, o, j], -1).astype(float)
        out[name] = np.stack([apply(x, s) for s in states])
    np.savez(path(y) / "control.npz", **out)


def prepare(y):
    start = time.monotonic()
    lock = read(ROOT / "lock.json")
    assert lock["config"] == CFG
    root = path(y)
    root.mkdir(exist_ok=False)
    maps = calibrate(y, lock)
    write(root / "maps.json", maps)
    records = maps["records"]
    states = [None] + [s[U] for s in records.values()]
    h = read(folder(y) / "sealed.json")
    assert sha(folder(y) / "sealed.json") == lock["parents"][str(y)]["sealed"]
    assert sum(v["extra"] for v in h["seams"].values()) == 2652
    tasks = {}
    for t, a in h["tasks"].items():
        f = folder(y) / "scores" / (t + ".npz")
        assert sha(f) == a["sha"]
        v = np.load(f)
        x = v["x"]
        assert len(x) == a["end"] - a["start"] and np.array_equal(v["Z"], x[:, 0])
        if t in records:
            info = lock["devices"][t]
            assert (info["start"], info["end"]) == (a["start"], a["end"])
            r, c = parts(x).T
            assert np.array_equal(r, v["OJ"])
            np.testing.assert_allclose(r + c, v["Z"], atol=1e-13, rtol=0)
            s = records[t]
            z = {}
            for k in [*ARMS, "resetR", "resetC"]:
                z[k] = (
                    z[k.replace("local", "pool")]
                    if t == "PSM" and k.endswith("local")
                    else apply(x, s[k])
                )
            m, b = s["mono"]
            z.update(R=r, C=c, mono=np.arcsinh((x[:, 0] - m) / b))
            z["V7-U"] = v["U"]
            ids = np.argsort(z["Z"], kind="stable")
            assert np.array_equal(
                np.sign(np.diff(z["Z"][ids])), np.sign(np.diff(z["mono"][ids]))
            )
            np.savez(root / (t + ".npz"), **z)
            target = root / (t + ".npz")
        else:
            target = root / (t + ".npy")
            np.save(target, np.stack([apply(x, s) for s in states]))
        tasks[t] = dict(**{k: v for k, v in a.items() if k != "sha"}, sha=sha(target))
    controls(y, states)
    write(
        root / "seal.json",
        dict(
            seed=y,
            maps=sha(root / "maps.json"),
            tasks=tasks,
            control=sha(root / "control.npz"),
            order=["Z", *records],
            seconds=time.monotonic() - start,
        ),
    )
    print("sealed", y)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register()
    else:
        prepare(int(sys.argv[1]))
