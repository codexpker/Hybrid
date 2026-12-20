"""Require immutable scores, source thresholds, and evidence identities before labels."""

from collections import defaultdict

import numpy as np

from ..tf_five.plan import WIDTH
from .plan import (
    REF,
    ROOT,
    SEEDS,
    SRC,
    STATES,
    base,
    digest,
    prior,
    read,
    v12,
    write,
)
from .score import folder, tasks


def bank_check(k, d, doc):
    orig = v12.ROOT / d.relative_to(ROOT)
    m = read(orig / "done.json")
    assert m["sha"] == digest(orig / "bank.npz")
    diffs = defaultdict(float)
    with np.load(orig / "bank.npz") as old, np.load(d / "bank.npz") as new:
        for name in old.files:
            a, b = old[name], new[name]
            if name == "labels" or name.startswith("receiver_"):
                np.testing.assert_array_equal(a, b)
                continue
            key = "alternate" if name.startswith("swap_") else "names"
            keep = (
                REF
                if key == "names"
                else [
                    n
                    for n in doc[key]
                    if n in m[key] and n.removeprefix("sync.") in REF
                ]
            )
            for n in keep:
                diffs[n] = max(
                    diffs[n],
                    float(
                        abs(a[..., m[key].index(n)] - b[..., doc[key].index(n)]).max()
                    ),
                )
    assert max(diffs.values()) < 2e-5
    return dict(diffs)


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
            and doc["score_code"] == digest(SRC / "score.py")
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
    assert len(ledgers) == 6 and len(entries) == 978
    lock = read(ROOT / "lock.json")
    for k, asset in lock["assets"].items():
        assert all(digest(prior.ROOT / f) == h for f, h in asset["prior_files"].items())
        p = ROOT / f"scores/{k}/select"
        c = read(p / "done.json")
        assert np.quantile(np.load(p / "scores.npy"), 0.95, axis=0).tolist() == [
            c["cuts"][n] for n in c["names"]
        ]
    assert digest(prior.ROOT / "sealed.json") == lock["prior"]["seal"]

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
    assert digest(v12.ROOT / "sealed.json") == lock["v12"]["seal"]
    proof = {}
    write(
        ROOT / "sealed.json",
        dict(
            trained=stamp,
            raw=digest(ROOT / "raw.json"),
            shuffle=proof,
            lock=digest(ROOT / "lock.json"),
            cache={k: digest(ROOT / f"cache/{k}/done.json") for k in SEEDS},
        ),
    )
    print("sealed", len(entries), digest(ROOT / "sealed.json"))


if __name__ == "__main__":
    seal()
