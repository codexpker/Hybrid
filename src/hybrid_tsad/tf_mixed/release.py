"""Post-evaluation decision using fixed criteria. Publish aggregate evidence only."""

from pathlib import Path
import hashlib
import shutil
import platform
import torch
from ..tf_pool.common import ROOT as V6, write
from .common import (
    CFG,
    ROOT,
    OUT,
    folder,
    YEARS,
    DOM,
    MEAN,
    save,
    table,
    read,
    digest,
    locked,
)


def choose():
    p = table("paired").set_index(["domain", "seed", "arm", "reference"])
    mech = table("mechanisms")
    ix = mech[mech.noise == "both"].set_index(["seed", "arm", "task", "direction"])
    checks = []

    def test(d, k, v, cut=0, strict=True):
        checks.append(
            dict(
                domain=d,
                key=k,
                value=float(v),
                threshold=cut,
                op=">" if strict else ">=",
                passed=bool(v > cut if strict else v >= cut),
            )
        )

    cfg = CFG["selection"]
    useful = {}
    for d in DOM:
        for y in map(str, cfg["seeds"]):
            for t in ("S", "S-extra"):
                test(d, y + "_over_" + t, p.at[(d, y, "U", t), "AP"])
        test(d, "over_Z", p.at[(d, MEAN, "U", "Z"), "AP"])
        useful[d] = all(t["passed"] for t in checks if t["domain"] == d)
    test("both", "gain", p.at[("equal", MEAN, "U", "Z"), "AP"], cfg["focus"], False)
    test("SMD", "wins", p.at[("SMD", MEAN, "U", "Z"), "wins"], cfg["wins"], False)
    test("SMD", "without37", p.at[("SMD", MEAN, "U", "Z"), "without37"])
    for d in DOM:
        for k in ("both", "hEL", "hLE"):
            test(
                d,
                k,
                ix.at[(MEAN, d + "-U", "timing", k), "auc"],
                cfg["timing" if k == "both" else "h"],
                False,
            )
        test(
            d,
            "weak",
            ix.at[(MEAN, d + "-U", "confirm8", "both"), "auc"]
            - ix.at[(MEAN, "Z", "confirm8", "both"), "auc"],
            cfg["weak"],
            False,
        )
    save("criteria", checks)
    choice = dict(
        extra=useful,
        version="B3-U" if all(t["passed"] for t in checks) else cfg["fallback"],
    )
    write(OUT / "decision.json", choice)
    print(choice)


def archive():
    lock = locked()
    save(
        "isolation",
        [
            dict(
                task=k,
                query_start=v["query"][0],
                query_end=v["query"][1],
                first_start=v["lo"] - 191,
                **v,
            )
            for k, v in lock["devices"].items()
        ],
    )
    shutil.copyfile(ROOT / "lock.json", OUT / "lock.json")
    costs = []
    profiles = []
    tests = []
    weights = []
    network = {}
    for y in YEARS:
        w = read(folder(y) / "weights.json")
        s = read(folder(y) / "sealed.json")
        assert s["parameters"] == digest(folder(y) / "weights.json")
        assert w["lock"] == digest(ROOT / "lock.json") and w["gamma"] > 0
        profiles.extend(w.pop("proxy"))
        tests.extend(s["reload"])
        costs.extend(w["caches"])
        for k, v in w["fits"].items():
            row = dict(
                seed=y,
                arm=k,
                old_o=w["original"][0],
                old_j=w["original"][1],
                r_o=v["r"][0],
                r_j=v["r"][1],
                beta_o=v["beta"][0],
                beta_j=v["beta"][1],
                gamma=w["gamma"],
                threshold=v["cut"],
                without_W=v["off"],
            )
            if k != "Z":
                for a in (
                    "iterations",
                    "boundary",
                    "projected",
                    "seconds",
                    "finite_error",
                ):
                    row[a] = v[a]
                for phase in ["initial", "final"]:
                    f = v[phase]
                    for name, t in f.items():
                        if isinstance(t, list):
                            for i, q in enumerate(t):
                                row[phase + "_" + name + str(i)] = q
                        else:
                            row[phase + "_" + name] = t
            weights.append(row)
        network[y] = dict(
            parent=w["parent"],
            state=w["network"],
            weights=s["parameters"],
            sealed=digest(folder(y) / "sealed.json"),
            fit_seconds=w["seconds"],
            seal_seconds=s["seconds"],
        )
        # Complete coefficient manifest including the proxy diagnostics hash.
        shutil.copyfile(folder(y) / "weights.json", OUT / f"{y}_weights.json")
        shutil.copyfile(folder(y) / "sealed.json", OUT / f"{y}_sealed.json")
    save("coefficients", weights)
    save("proxy", profiles)
    save("reload", tests)
    save("cost", costs)
    assert len(costs) == 75 and sum(t["n"] for t in costs) == 607233
    meta = {k: read(ROOT / (k + ".json")) for k in ("measure", "mechanisms")}
    meta.update(
        parent=CFG["parent"],
        v6=digest(V6 / "release/identity.json"),
        python=platform.python_version(),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        seeds=network,
        elapsed=max(
            (ROOT / (k + ".json")).stat().st_mtime for k in ("measure", "mechanisms")
        )
        - lock["started"],
        cache_seconds=sum(t["seconds"] for t in costs),
        source={
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in Path(__file__).parent.iterdir()
            if p.suffix in (".py", ".json")
        },
    )
    write(OUT / "identity.json", meta)
    write(
        OUT / "checksums.json",
        {
            p.name: digest(p)
            for p in sorted(OUT.iterdir())
            if p.suffix in (".csv", ".json") and p.name != "checksums.json"
        },
    )


if __name__ == "__main__":
    choose()
    archive()
