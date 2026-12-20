"""Only a complete, content-verified ledger opens the real evaluation gate."""

from collections import defaultdict
import numpy as np
from .score import tasks, folder
from .plan import (
    ROOT,
    read,
    write,
    digest,
    base,
    SRC,
    SEEDS,
    STATES,
    ORDER,
    C,
    D,
    T,
    sha,
)
from ..tf_five.plan import WIDTH
import torch


def bank_check(k, d, doc):
    ref = base.ROOT / d.relative_to(ROOT)
    hist = read(ref / "done.json")
    assert hist["sha"] == digest(ref / "bank.npz")
    check = {}
    with np.load(ref / "bank.npz") as orig, np.load(d / "bank.npz") as new:
        for name in orig.files:
            if name.startswith("receiver_") or name == "labels":
                np.testing.assert_array_equal(new[name], orig[name])
                continue
            x, y = new[name], orig[name]
            alt = name.startswith("swap_")
            key = "alternate" if alt else "names"
            for a, b in [
                (C, "C.Z"),
                (D, "D.Z"),
                ("Z0", "Z0.Z"),
                ("eo", "own"),
                ("ej", "joint.C.Z"),
                ("W", "W"),
            ]:
                e = float(
                    np.abs(x[..., doc[key].index(a)] - y[..., hist[key].index(b)]).max()
                )
                check[a] = max(check.get(a, 0), e)
    assert max(check.values()) < 2e-4, check
    return check


def shuffle(axis, k):
    from .model import frozen

    scale = frozen(k)
    records = []
    for i, (name, r) in enumerate(axis.items()):
        n = r["hi"] - r["lo"]
        assert n >= 2
        perm = np.random.default_rng(np.random.SeedSequence([91220004, i])).permutation(
            n
        )
        ix = np.empty_like(perm)
        ix[perm] = np.roll(perm, 1)
        assert (ix != np.arange(n)).all()
        keys = [
            C,
            *ORDER,
            *["a." + c for c in ORDER],
            "delta." + T,
            "Adaptive.off",
            T,
            "coverage",
        ]
        values = []
        for path, a, b in r["parts"]:
            d = ROOT / path
            cols = read(d / "done.json")["names"]
            values.append(
                np.load(d / "scores.npy", mmap_mode="r")[
                    a:b, [cols.index(x) for x in keys]
                ]
            )
        z = torch.from_numpy(np.concatenate(values)).contiguous().cuda()
        assert z.shape == (n, len(keys))
        w = z[:, 5:9]
        assert (w.sum(1) - 4).abs().max() < 2e-6

        def replay(gate):
            h = scale.mix(z[:, :5], gate.masked_fill((z[:, -1] == 0)[:, None], 1))
            return torch.stack((h, h + z[:, 9]), 1)

        err = float((replay(w) - z[:, 10:12]).abs().max())
        assert err < 2e-5
        path = ROOT / f"shuffle/{k}/{name}.npy"
        path.parent.mkdir(exist_ok=True, parents=True)
        np.save(path, replay(w[torch.from_numpy(ix).cuda()]).cpu().numpy())
        records.append(
            dict(
                name=name,
                ordinal=i,
                n=n,
                permutation=sha(ix.tobytes()),
                sha=digest(path),
                reload=err,
            )
        )
    return records


def seal():
    stamp = digest(ROOT / "trained.json")
    alljobs = list(tasks())
    ledgers = defaultdict(dict)
    entries = []
    groups = defaultdict(list)
    replicas = {}
    for j in alljobs:
        d = folder(j)
        doc = read(d / "done.json")
        assert (
            doc["job"] == j
            and doc["trained"] == stamp
            and doc["code"] == digest(SRC / "panel.py")
        )
        controlled = j["name"] == "controlled"
        p = d / ("bank.npz" if controlled else "scores.npy")
        assert digest(p) == doc["sha"]
        k = j["seed"]
        entries.append(
            dict(
                path=d.relative_to(ROOT).as_posix(),
                sha=doc["sha"],
                seconds=doc["seconds"],
                device=doc["device"],
                seed=k,
            )
        )
        if controlled:
            replicas[str(k) + "/bank"] = bank_check(k, d, doc)
        else:
            replicas[d.relative_to(ROOT).as_posix()] = doc["history"]
        entries[-1].update(
            receipt=digest(d / "done.json"),
            seams=doc.get("seams", []),
            start=doc["start"],
        )
        if controlled or j["name"] == "select":
            continue
        name = j["name"]
        groups[k, name].append(j)
        assert j["b"] - j["a"] == doc["n"] and doc["names"]
        for mode, (lo, hi) in [
            ("public", j["public"]),
            ("query", j["query"] or (0, 0)),
        ]:
            left, right = max(j["a"], lo), min(j["b"], hi)
            if left >= right:
                continue
            rec = ledgers[k, mode].setdefault(
                name, dict(lo=lo, hi=hi, pos=lo, file=j["file"], parts=[])
            )
            assert rec["pos"] == left
            rec["pos"] = right
            rec["parts"].append(
                [d.relative_to(ROOT).as_posix(), left - j["a"], right - j["a"]]
            )
    for (k, mode), axis in ledgers.items():
        assert all(r["pos"] == r["hi"] for r in axis.values())
        assert len(axis) == (67 if mode == "public" else 29)
        assert sum(r["hi"] - r["lo"] for r in axis.values()) == (
            1253722 if mode == "public" else sum(WIDTH.values())
        )
        assert axis == read(base.ROOT / f"{mode}_{k}.json")
        write(ROOT / f"{mode}_{k}.json", axis)
    assert len(ledgers) == 6

    for k in SEEDS:
        pub = ledgers[k, "public"]
        query = ledgers[k, "query"]
        assert sum(max(0, q["hi"] - pub[n]["hi"]) for n, q in query.items()) == 2652
        for mode in ("public", "query"):
            for name in ledgers[k, mode]:
                assert set(STATES) <= set(
                    read(ROOT / ledgers[k, mode][name]["parts"][0][0] / "done.json")[
                        "names"
                    ]
                )
    write(
        ROOT / "raw.json",
        dict(
            trained=stamp,
            entries=entries,
            history=replicas,
            axes={f"{m}_{k}": digest(ROOT / f"{m}_{k}.json") for k, m in ledgers},
        ),
    )
    proof = {k: shuffle(ledgers[k, "public"], k) for k in SEEDS}
    assert len({tuple(r["permutation"] for r in x) for x in proof.values()}) == 1
    write(
        ROOT / "sealed.json",
        dict(trained=stamp, raw=digest(ROOT / "raw.json"), shuffle=proof),
    )
    print("sealed", len(entries), digest(ROOT / "sealed.json"))


if __name__ == "__main__":
    seal()
