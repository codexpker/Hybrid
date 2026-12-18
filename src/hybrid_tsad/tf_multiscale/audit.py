"""Offline release verification using only the public checkout and Python 3."""

from pathlib import Path
import hashlib
import json
import math
import csv
from collections import Counter
from statistics import mean

SRC = Path(__file__).resolve().parent
D = SRC.parents[2] / "docs/experiments/tf_multiscale_1218"


def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(k):
    return json.loads((D / (k + ".json")).read_text(encoding="utf-8"))


def table(k):
    with (D / (k + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def equal(a, b):
    assert math.isclose(a, b, abs_tol=1e-11, rel_tol=1e-11), (a, b)


def run():
    meta = load("identity")
    for k, v in load("checksums").items():
        assert sha(D / k) == v, k
    for k, v in meta["source"].items():
        assert sha(SRC / k) == v, k
    for k, v in load("plan")["code"].items():
        assert sha(SRC.parent / k) == v, k
    assert load("verified")["seal"] == sha(D / "seal.json") == meta["scores"]
    assert load("seal")["stamp"] == sha(D / "frozen.json")
    assert len(load("seal")["tasks"]) == 67 and load("replay")["tf_full"] == 0
    assert len(load("frozen")["coeff"]) == len(table("coefficients")) == 14
    init = set()
    for k, v in load("frozen")["sha"].items():
        r = load(k + "_final")
        assert (
            r["sha"] == v
            and r["complete"] == 32000
            and r["config"] == sha(D / "plan.json")
        )
        assert len({x["frozen"] for x in r["audit"].values()}) == 1
        if k != "A-MS":
            init.add(r["init"])
        assert len(table(k + "_trace")) == 2000
    assert len(init) == 1
    events = table("events")
    assert Counter(x["domain"] for x in events) == dict(
        SMD=322, SKAB=34, SWAT=35, PSM=71
    )
    units = table("unit_ap")
    assert len(units) == 63
    main = "AR-MS.ResMS"
    base = "T0.raw"
    models = {r["model"]: r for r in table("main")}
    for d in ("PSM", "SWAT", "SMD", "SKAB"):
        ev = [r for r in events if r["domain"] == d]
        rows = [r for r in units if r["domain"] == d]
        for m, v in models.items():
            equal(float(v[d]), mean(float(r[m]) for r in rows))
            if m == "Time-Generic":
                continue
            for item in ev:
                equal(
                    float(item["ap_" + m]),
                    sum(float(item[k + "_" + m]) for k in ("early", "mid", "late")),
                )
            equal(float(v[d]), sum(float(t["ap_" + m]) for t in ev))
        if len(rows) > 1:

            def diff(k):
                return float(models[k][d]) - float(models[base][d])

            recovery = next(
                float(r["recovered"])
                for r in table("recovery")
                if r["domain"] == d and r["model"] == main
            )
            equal(recovery, diff(main) / diff("DN-Read"))
            print(
                d,
                diff(main),
                sum(float(v[main]) > float(v[base]) for v in rows),
                len(rows),
                recovery,
            )
    gates = load("decision")
    for r in gates["conditions"]:
        assert r["passed"] == (
            r["value"] > r["threshold"]
            if r["comparison"] == ">"
            else r["value"] >= r["threshold"]
        )
    assert gates["advance"] == all(r["passed"] for r in gates["conditions"])
    print("verified", len(events), "events; advance", gates["advance"])


if __name__ == "__main__":
    run()
