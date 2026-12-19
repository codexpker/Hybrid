"""Only a complete, content-verified ledger opens the real evaluation gate."""

from collections import defaultdict
import numpy as np
from .score import tasks, folder
from .plan import ROOT, read, write, digest, manifest, verify, SRC, WIDTH
from ..tf_pool.common import folder as old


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
            and doc["code"] == digest(SRC / "inference.py")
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
    for (k, name), jobs in groups.items():
        lo, hi = jobs[0]["public"]
        meta = read(old(k) / "seal.json")
        ref = old(k) / "scores" / (name + ".npy")
        assert digest(ref) == meta["tasks"][name]["sha"]
        original = np.load(ref, mmap_mode="r")
        errors = []
        for j in jobs:
            d = folder(j)
            data = np.load(d / "scores.npy", mmap_mode="r")
            cols = read(d / "done.json")["names"]
            assert np.isfinite(data).all()
            for key, standard in [
                ("Z0.Z", "B3"),
                ("B2", "B2"),
                ("W", "W"),
                ("W1", "W1"),
            ]:
                start = j["a"] - lo
                stop = min(j["b"], hi) - lo
                if stop > start:
                    errors.append(
                        float(
                            np.abs(
                                data[: stop - start, cols.index(key)]
                                - original[start:stop, meta["columns"].index(standard)]
                            ).max()
                        )
                    )
            assert all(
                np.array_equal(
                    data[:, cols.index(h + ".Z")],
                    data[:, cols.index("off." + p + ".Z")],
                )
                for h, p in (("A", "B"), ("C", "D"))
            )
        replicas[f"{k}/{name}"] = max(errors)
    for (k, mode), axis in ledgers.items():
        assert all(r["pos"] == r["hi"] for r in axis.values())
        assert len(axis) == (67 if mode == "public" else 29)
        assert sum(r["hi"] - r["lo"] for r in axis.values()) == (
            1253722 if mode == "public" else sum(WIDTH.values())
        )
        write(ROOT / f"{mode}_{k}.json", axis)
    assert len(ledgers) == 6
    query = []
    for j in manifest()["query"]:
        names = ledgers[j["seed"], "query"]
        key = j["parent"] + "." + j["model"].split("/")[-1]
        total = 0
        for name, r in names.items():
            if (name == "PSM") != (j["domain"] == "PSM"):
                continue
            for sub, a, b in r["parts"]:
                assert key in read(ROOT / sub / "done.json")["names"]
                total += b - a
        assert total == j["n"]
        query.append(dict(j, n=total))
    verify("query", query)
    assert max(replicas.values()) < 0.002, max(replicas.items(), key=lambda x: x[1])
    write(
        ROOT / "sealed.json",
        dict(trained=stamp, rows=query, entries=entries, reload=replicas),
    )
    print("Sealed", len(entries), len(query), max(replicas.values()))


if __name__ == "__main__":
    seal()
