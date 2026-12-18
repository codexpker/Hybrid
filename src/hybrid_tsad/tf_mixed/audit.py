"""Offline check of the published evidence, using only the standard library."""

import csv
import json
import hashlib
import math
from statistics import mean
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parent
D = CODE.parents[2] / "docs/experiments/tf_mixed_1218"


def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rows(k):
    with (D / (k + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read(k):
    return json.loads((D / (k + ".json")).read_text(encoding="utf8"))


def eq(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-11), (a, b)


def run():
    for k, h in read("checksums").items():
        assert sha(D / k) == h, k
    meta = read("identity")
    for k, h in meta["source"].items():
        assert sha(CODE / k) == h, k
    lock = read("lock")
    cfg = lock["config"]
    assert (
        cfg == json.loads((CODE / "plan.json").read_text()) and lock["valid"] == 32000
    )
    assert meta["v6"] == sha(D.parent / "tf_pool_1218/identity.json")
    for t, v in lock["devices"].items():
        assert v["lo"] - 191 >= v["origin"] and v["hi"] < v["query"][0] - 191
    for y in cfg["years"]:
        w = read(f"{y}_weights")
        s = read(f"{y}_sealed")
        assert (
            sha(D / f"{y}_weights.json") == s["parameters"]
            and sha(D / f"{y}_sealed.json") == meta["seeds"][str(y)]["sealed"]
        )
        assert w["lock"] == sha(D / "lock.json")
        assert len(w["fits"]) == 5 and max(w["zero_error"].values()) < 1e-10
        assert len(w["caches"]) == 25 and len({t["network"] for t in w["caches"]}) == 1
        assert sum(v["n"] for v in w["caches"]) == 202411
        assert len(s["tasks"]) == 67 and len(s["support"]) == 29
        for d, n in cfg["query"].items():
            assert (
                sum(
                    t["end"] - t["start"]
                    for t in s["tasks"].values()
                    if t["domain"] == d
                )
                == n
            )
        for k, v in w["fits"].items():
            for i, x in enumerate(v["r"]):
                assert 0 <= x <= 4
                eq(x * w["original"][i], v["beta"][i])
            if k != "Z":
                assert v["projected"] < 1e-6 and v["finite_error"] < 1e-8
        for v in s["reload"]:
            assert max(v["fold"], v["batch"], v["public"] or 0) < 0.002
    sums = defaultdict(float)
    for v in rows("events"):
        eq(sum(float(v[k]) for k in ("early", "mid", "late")), v["ap"])
        sums[v["seed"], v["arm"], v["task"]] += float(v["ap"])
    units = defaultdict(list)
    for v in rows("units"):
        k = (v["seed"], v["domain"], v["arm"])
        if k[1] in cfg["query"]:
            eq(v["AP"], sums[k[0], k[2], v["file"]])
        units[k].append(float(v["AP"]))
    main = {}
    for v in rows("main"):
        k = (v["seed"], v["domain"], v["arm"])
        assert len(units[k]) == dict(PSM=1, SMD=28, SWAT=1, SKAB=33)[k[1]]
        eq(mean(units[k]), v["AP"])
        main[k] = float(v["AP"])
    for row in rows("paired"):
        y, d = row["seed"], row["domain"]
        eq(
            row["AP"],
            mean(
                main[y, t, row["arm"]] - main[y, t, row["reference"]]
                for t in (cfg["query"] if d == "equal" else [d])
            ),
        )
    gate = []
    for v in rows("criteria"):
        a, b = float(v["value"]), float(v["threshold"])
        gate.append(a > b if v["op"] == ">" else a >= b)
        assert gate[-1] == (v["passed"] == "True")
    assert len(gate) == 21
    assert read("decision")["version"] == ("B3-U" if all(gate) else "B3-Z")
    print("verified", read("decision"))


if __name__ == "__main__":
    run()
