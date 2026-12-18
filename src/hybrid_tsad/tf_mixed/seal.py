"""Read only archived outputs and numeric coordinates. Seal every score before label join."""

import sys
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau
from ..lag_masked.data import INPUT, gather, write
from ..tf_pool.common import ROOT as V6, folder as old
from ..tf_pool.scores import weak, ALL
from ..conditional_response.campaign import wait
from .common import ARMS, ROOT, folder, read, digest, locked, score
from .inference import Endpoint, state, components


def tau(a, b):
    return float(kendalltau(a, b).statistic) if len(set(b.tolist())) > 1 else 1.0


@torch.no_grad()
def reload(y, weights, lock):
    a = dict(np.load(ROOT / "plans.npz"))
    z = Endpoint(y)
    checks = []
    for d in ("PSM", "SMD"):
        j = 0
        for t, v in lock["devices"].items():
            if (t == "PSM") != (d == "PSM"):
                continue
            ix = np.flatnonzero((a[d + "record"] == j) & a["valid"])[:3]
            path = INPUT / t / "numeric.npy"
            assert digest(path) == v["numeric"]
            x = np.load(path, mmap_mode="r")
            end = a[d + "end"][ix]
            win = gather(x, end).mT.contiguous()
            torch.testing.assert_close(
                win[:, :, -1],
                torch.tensor(x[end], device="cuda", dtype=torch.float32),
                equal_nan=True,
            )
            p = folder(y) / (d + str(ix[0] // 4000 * 4000)) / "bank.npz"
            with np.load(p) as bank:
                cached = bank["values"][0, np.searchsorted(bank["idx"], ix)]
            diff = float(abs(components(z, win).cpu().numpy() - cached).max())
            assert diff < 0.002
            checks.append(dict(record=t, cache_error=diff))
            j += 1
    assert len(checks) == 29
    report = []
    for k in ARMS:
        m = Endpoint(y, k)
        assert state(m.m) == weights["network"] and m.g == z.g
        for t in ("PSM", "machine-1-1"):
            v = lock["devices"][t]
            q = np.linspace(v["query"][0], v["query"][1] - 1, 33).astype(int)
            x = gather(
                np.load(INPUT / t / "numeric.npy", mmap_mode="r"), q - v["origin"]
            ).mT.contiguous()
            table = np.load(folder(y) / "scores" / (t + ".npz"))
            expected = (
                table["U" if k.endswith("-U") else k]
                if k in ("Z", "S", "S-extra", ("PSM" if t == "PSM" else "SMD") + "-U")
                else None
            )
            p, rows, ref, _ = z.m(x, detail=True)
            r, after, u, _ = m.m(x, detail=True)
            assert torch.equal(p, r) and torch.equal(
                z.g * weak(ref)[0], m.g * weak(u)[0]
            )
            assert all(
                torch.equal(a, b)
                for left, right in zip(rows["back32"], after["back32"])
                for a, b in zip(left, right)
            )
            before = z.m.own.views(x, x.isfinite(), 16)
            assert len(before) == 5 and torch.equal(
                before, m.m.own.views(x, x.isfinite(), 16)
            )
            raw = components(z, x).cpu().numpy().astype(float)
            a = m(x).cpu().numpy()
            b = torch.cat([m(v) for v in x.split(16)]).cpu().numpy()
            direct = score(raw, weights["fits"][k]["r"])
            if k == "Z":
                assert np.array_equal(raw[:, 0], a)
            err = float(abs(a - direct).max())
            batch = float(abs(a - b).max())
            oldscore = expected[q - v["query"][0]] if expected is not None else direct
            cache = float(abs(a - oldscore).max())
            assert max(err, batch, cache) < 0.002
            report.append(
                dict(
                    seed=y,
                    arm=k,
                    file=t,
                    fold=err,
                    batch=batch,
                    public=cache if expected is not None else None,
                    tau=tau(a, direct),
                    batch_tau=tau(a, b),
                    cache_tau=tau(a, oldscore) if expected is not None else None,
                )
            )
    return report, checks


def controls(y, weights):
    path = old(y) / "controlled.npz"
    assert digest(path) == read(path.with_suffix(".json"))["sha"]
    data = np.load(path)
    w = np.array(weights["original"], dtype="float32")
    res = {"labels": data["labels"]}
    for name in data.files:
        if name.startswith(("ideal", "labels")):
            continue
        t = data[name][..., 0]
        z, off, eo, ej = [
            t[ALL.index(k)] for k in ["B3", "B2", "back32.own", "back32.joint"]
        ]
        o, j = [
            (torch.from_numpy(v).cuda().asinh() * float(b)).cpu().numpy()
            for v, b in zip((eo, ej), w)
        ]
        for m, e in [("noOwn", o), ("noJoint", j)]:
            assert abs(off - t[ALL.index(m)] - e).max() < 1e-5
        a = np.stack([z, o, j], -1).astype(float)
        for k in ARMS:
            r = weights["fits"][k]["r"]
            res[k + "_" + name] = score(a, r)
            if k.endswith("-U"):
                res[k + "-off_" + name] = score(
                    np.stack([off, o, j], -1).astype(float), r
                )
    c = folder(y) / "control.npz"
    np.savez(c, **res)
    return digest(c)


def run(y):
    wait(folder(y) / "weights.json")
    start = time.monotonic()
    lock = locked()
    p = folder(y)
    w = read(p / "weights.json")
    assert w["lock"] == digest(ROOT / "lock.json")
    h = read(old(y) / "seal.json")
    assert digest(old(y) / "seal.json") == read(old(y) / "verified.json")["seal"]
    dest = p / "scores"
    dest.mkdir(exist_ok=True)
    tasks = {}
    net = Endpoint(y)
    seams = {}
    panels = pd.read_csv(
        V6 / "release/panels.csv",
        usecols=["seed", "task", "file", "domain", "start", "end"],
    )
    for row in panels[panels.seed == y].itertuples():
        t, d = row.task, row.domain
        path = old(y) / "scores" / (t + ".npy")
        assert digest(path) == h["tasks"][t]["sha"]
        a, b = row.start, row.end
        if t in lock["devices"]:
            v = lock["devices"][t]
            assert [a, b] == v["public"]
            a, b = v["query"]
            assert a - 191 > v["hi"]
        z = np.load(path, mmap_mode="r")[a - row.start : b - row.start]
        assert len(z) == min(row.end, b) - a and a >= row.start
        s, o, j, eo, ej, proto, weak_z = [
            z[:, h["columns"].index(q)].astype(float)
            for q in ("B3", "B2.bo", "B2.bj", "B2.Eo", "B2.Ej", "B2.proto", "W")
        ]
        if b > row.end:
            assert d == "SMD"
            q = np.arange(row.end - 4, b)
            path = INPUT / t / "numeric.npy"
            assert digest(path) == v["numeric"]
            windows = gather(
                np.load(path, mmap_mode="r"), q - v["origin"]
            ).mT.contiguous()
            with torch.no_grad():
                extra = (
                    torch.cat([components(net, chunk) for chunk in windows.split(48)])
                    .cpu()
                    .numpy()
                    .astype(float)
                )
            seam = abs(extra[:4, :3] - np.stack([s, o, j], 1)[-4:]).max()
            assert seam < 0.002
            seams[t] = dict(extra=b - row.end, error=float(seam))
            s, o, j, proto, eo, ej, gw = [
                np.r_[orig, col[4:]]
                for orig, col in zip(
                    (s, o, j, proto, eo, ej, weak_z * w["gamma"]), extra.T
                )
            ]
        else:
            gw = weak_z * w["gamma"]
        assert len(s) == b - a and np.isfinite(s).all()
        x = np.stack([s, o, j], 1)
        arms = {k: score(x, w["fits"][k]["r"]) for k in ARMS}
        assert np.array_equal(s, arms["Z"])
        if d in ("PSM", "SMD"):
            u = d + "-U"
            ro, rj = w["fits"][u]["r"]
            arms = {k: arms[k] for k in ("Z", "S", "S-extra")} | dict(
                U=arms[u],
                Eo=eo,
                Ej=ej,
                OJ=o + j,
                resetOwn=score(x, [1, rj]),
                resetJoint=score(x, [ro, 1]),
            )
        path = dest / (t + ".npz")
        np.savez(path, **arms, x=x, proto=proto, gammaW=gw)
        tasks[t] = dict(domain=d, file=row.file, start=a, end=b, sha=digest(path))
    assert len(tasks) == 67
    ctrl = controls(y, w)
    report, checks = reload(y, w, lock)
    write(
        p / "sealed.json",
        dict(
            seed=y,
            parameters=digest(p / "weights.json"),
            tasks=tasks,
            seams=seams,
            ctrl=ctrl,
            reload=report,
            support=checks,
            seconds=time.monotonic() - start,
        ),
    )
    print("sealed", y)


if __name__ == "__main__":
    run(int(sys.argv[1]))
