"""Offline verification. Standard library only; no private time series or weights."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import csv
import json
import hashlib
import math

SRC = Path(__file__).resolve().parent
D = SRC.parents[2] / "docs/experiments/tf_pool_1218"


def read(name):
    return json.loads((D / (name + ".json")).read_text(encoding="utf8"))


def rows(name):
    with (D / (name + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def equal(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-11), (a, b)


def audit():
    for k, h in read("checksums").items():
        assert sha(D / k) == h, k
    identity = read("identity")
    for k, v in identity["source"].items():
        assert sha(SRC / k) == v, k
    assert sum(r["fitted"] == "True" for r in rows("coefficients")) == 17
    assert len(list(rows("gamma"))) == 6
    for y, v in identity["seeds"].items():
        assert read(y + "_verified")["seal"] == v["seal"] == sha(D / (y + "_seal.json"))
        assert v["heads"] == read(y + "_frozen")["heads"]
        assert sum(read(y + "_heads")["counts"].values()) == 1000
        assert len(read(y + "_seal")["tasks"]) == 67
        assert read(y + "_replay")["windows"] == 1253722
        if y != "2025":
            for k in ("TF", "A-MS", "AR-MS", "AR16"):
                obj = read(y + "_" + k)
                assert obj["sha"] == v[k]
                if k == "TF":
                    assert (
                        obj["config"]["steps"] == 2000
                        and obj["audit"][-1]["step"] == 2000
                    )
                else:
                    assert len(list(rows(y + "_" + k + "_trace"))) == 2000
                    assert len({q["frozen"] for q in obj["audit"].values()}) == 1
    units = defaultdict(dict)
    for r in rows("unit_ap"):
        units[r["seed"], r["domain"]][r["file"]] = r
    events = defaultdict(float)
    counts = Counter()
    for r in rows("events"):
        counts[r["seed"], r["model"], r["domain"]] += 1
        equal(sum(float(r[k]) for k in ("early", "mid", "late")), float(r["ap"]))
        events[r["seed"], r["model"], r["domain"]] += float(r["ap"])
    for r in rows("main"):
        y, m = r["seed"], r["model"]
        for d, n in [("PSM", 71), ("SWAT", 35), ("SMD", 322), ("SKAB", 34)]:
            assert counts[y, m, d] == n
            equal(float(r[d]), events[y, m, d])
            equal(float(r[d]), mean(float(x[m]) for x in units[y, d].values()))
    for d, n in [("SMD", 28), ("SKAB", 33)]:
        merged = units["2026-27", d]
        assert len(merged) == n
        for f, r in merged.items():
            for m in ("B0", "B1", "B2", "B2-end", "B3", "T0.raw"):
                equal(
                    float(r[m]),
                    mean(float(units[y, d][f][m]) for y in ("2026", "2027")),
                )
    gate = read("decision")
    for m, v in gate["gates"].items():
        checks = [r for r in rows("criteria") if r["model"] == m]
        assert checks
        for r in checks:
            a, b = float(r["value"]), float(r["threshold"])
            assert (r["passed"] == "True") == (a > b if r["op"] == ">" else a >= b)
        assert all(r["passed"] == "True" for r in checks) == v
    print("Verified", gate)


if __name__ == "__main__":
    audit()
