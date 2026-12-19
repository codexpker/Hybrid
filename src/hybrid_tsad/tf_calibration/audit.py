"""Public, standard-library-only consistency tests. No label banks needed."""

import json
import csv
import hashlib
import math
from collections import defaultdict
from statistics import mean, median
from pathlib import Path

CODE = Path(__file__).resolve().parent
D = CODE.parents[2] / "docs/experiments/tf_calibration_1219"
Y = ["2025", "2026", "2027", "2026-27"]


def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(k):
    return json.loads((D / (k + ".json")).read_text(encoding="utf8"))


def rows(k):
    with (D / (k + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def eq(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-11), (a, b)


def index(name, *fields):
    v = rows(name)
    d = {tuple(r[k] for k in fields): r for r in v}
    assert len(d) == len(v)
    return d


def run():
    for parent, refs in [
        (D, read("checksums")),
        (CODE, read("identity")["source"]),
        (D.parent, read("comparison")),
    ]:
        for k, h in refs.items():
            assert sha(parent / k) == h, k
    lock = read("lock")
    cfg = lock["config"]
    assert cfg == json.loads((CODE / "plan.json").read_text())
    assert sha(D / "lock.json") == read("identity")["registration"]
    for k, h in cfg["refs"].items():
        assert sha(D.parent / "tf_mixed_1218" / (k + ".json")) == h
    assert sha(D.parent / "tf_pool_1218/identity.json") == cfg["v6"]
    for d, n in cfg["query"].items():
        a = [v for v in lock["devices"].values() if v["domain"] == d]
        assert (
            sum(v["count"] for v in a) == 32000
            and sum(v["end"] - v["start"] for v in a) == n
        )
        assert min(v["start"] - 192 - v["last"] for v in a) >= 0
    for y in Y[:3]:
        s = read(y + "_seal")
        assert s["maps"] == sha(D / (y + "_maps.json")) and len(s["tasks"]) == 67
        m = read(y + "_maps")
        assert (
            m["lock"] == sha(D / "lock.json")
            and m["network"] == lock["parents"][y]["state"]
        )
        for t, v in m["records"].items():
            for arm in cfg["arms"][1:]:
                r = v[arm]
                assert r["n"] == (
                    32000 if arm.endswith("pool") else lock["devices"][t]["count"]
                )
                for i in range(2):
                    floor = max(1e-6, 0.1 * v["S-pool"]["iqr"][i])
                    eq(r["width"][i], max(r["iqr"][i], floor))
                    assert r["clamped"][i] == (r["iqr"][i] < floor)
            for arm, i in [("resetR", 0), ("resetC", 1)]:
                for k in ["center", "width"]:
                    eq(v[arm][k][i], v["S-local"][k][i])
                    eq(v[arm][k][1 - i], v["U-local"][k][1 - i])
    for r in rows("reload"):
        assert float(r["max_deviation"]) < 1e-5
    for r in rows("gradients"):
        eq(
            r["total"],
            sum(float(r[k]) for k in ("source_BCE", "source_weak", "same", "other")),
        )
        eq(r["other"], float(r["other_unedited"]) + float(r["other_edit_effect"]))
        assert float(r["max_error"]) < 1e-12
    events = defaultdict(float)
    for r in rows("events"):
        eq(r["ap"], sum(float(r[k]) for k in ("early", "mid", "late")))
        events[r["seed"], r["file"], r["arm"]] += float(r["ap"])
    units = index("units", "seed", "file", "arm")
    assert len(events) == len(units) == 4 * 29 * 6
    for k, v in units.items():
        eq(events[k], v["AP"])
    scores = index("attribution", "seed", "file")
    ref = index("../tf_mixed_1218/attribution", "seed", "task", "arm")
    for (y, t), r in scores.items():
        eq(r["mono"], r["Z"])
        for f, b in [("R", "OJ"), ("Z", "Z"), ("V7-U", "U")]:
            eq(r[f], ref[y, t, b]["AP"])
        for k in cfg["arms"]:
            eq(r[k], units[y, t, k]["AP"])
        if y == Y[-1]:
            for k in cfg["arms"]:
                eq(r[k], mean(float(scores[i, t][k]) for i in Y[1:3]))
    pairs = index("paired", "seed", "domain", "contrast")
    old = index("../tf_mixed_1218/paired", "seed", "domain", "arm", "reference")
    checks = {}
    for y in Y:
        for d in ["PSM", "SMD", "equal"]:
            for field in ("AP", "lo", "hi"):
                eq(pairs[y, d, "V7-U - Z"][field], old[y, d, "U", "Z"][field])
        s = []
        for d in ["PSM", "SMD"]:
            for base in ["Z", "S-local", "U-pool"]:
                a = {
                    t: float(r["U-local"]) - float(r[base])
                    for (i, t), r in scores.items()
                    if i == y and r["domain"] == d
                }
                p = pairs[y, d, "U-local - " + base]
                eq(mean(a.values()), p["AP"])
                if d == "SMD":
                    eq(median(a.values()), p["median"])
                    eq(sum(v > 0 for v in a.values()), p["wins"])
                    eq(
                        mean(v for t, v in a.items() if t != "machine-3-7"),
                        p["without37"],
                    )
                if base == "Z":
                    s.append(mean(a.values()))
                    if d == "SMD":
                        checks[y + " wins"] = p["wins"]
                        checks[y + " without37"] = p["without37"]
                checks[f"{y} {d} U-local - {base}"] = p["AP"]
        checks[y + " equal"] = mean(s)
    for name, key, metric in [
        ("mechanisms", ["task", "direction", "noise"], "auc"),
        ("transfer", ["domain"], "AP"),
    ]:
        v = index(name, "seed", "mapping", *key)
        for (y, m, *k), r in v.items():
            if m == "SMD-mean":
                eq(
                    r[metric],
                    mean(
                        float(v[(y, t, *k)][metric])
                        for t in lock["devices"]
                        if t != "PSM"
                    ),
                )
            if (
                name == "mechanisms"
                and y == Y[-1]
                and m in ("PSM", "SMD-mean")
                and k[-1] == "both"
            ):
                if k[0] == "timing":
                    checks[m + " " + k[1]] = r["auc"]
                if k[:2] == ["confirm8", "both"]:
                    checks[m + " weak"] = float(r["auc"]) - float(
                        v[(y, "Z", *k)]["auc"]
                    )
    z = read("decision")
    assert len(z["criteria"]) == 29
    for r in z["criteria"]:
        eq(r["value"], checks[r["test"]])
        assert r["passed"] == (
            r["value"] > r["limit"]
            if r["operator"] == ">"
            else r["value"] >= r["limit"]
        )
    assert z["final"] == (
        "B3 + U-local"
        if all(r["passed"] for r in z["criteria"])
        else cfg["selection"]["fallback"]
    )
    print("V8 archive verified", z["final"])


if __name__ == "__main__":
    run()
