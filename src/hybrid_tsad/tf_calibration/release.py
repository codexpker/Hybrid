"""Freeze tabular evidence and apply the registered decision without selecting devices."""

import shutil
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from ..tf_pool.common import folder as old, ROOT as V6, write
from ..lag_masked.fusion_evaluate import labels, subset_metrics
from .core import ROOT, OUT, CFG, YEARS, MEAN, ARMS, sha, read, table, path, save, avg
from .replay import validate


def criteria(pair, mech):
    c = CFG["selection"]
    rules = []

    def add(test, value, target, strict=False):
        rules.append(
            dict(
                test=test,
                value=float(value),
                limit=target,
                operator=">" if strict else ">=",
                passed=bool(value > target if strict else value >= target),
            )
        )

    p = pair.set_index(["seed", "domain", "contrast"])
    for y in [*map(str, c["seeds"]), MEAN]:
        for d in ["PSM", "SMD"]:
            for k in ("Z", "S-local"):
                add(
                    f"{y} {d} U-local - {k}",
                    p.at[(y, d, "U-local - " + k), "AP"],
                    0,
                    True,
                )
        add(y + " equal", p.at[(y, "equal", "U-local - Z"), "AP"], c["min_gain"])
        h = p.loc[(y, "SMD", "U-local - Z")]
        add(y + " wins", h.wins, c["smd_wins"])
        add(y + " without37", h.without37, 0, True)
    for t in ("PSM", "SMD-mean"):
        v = mech[
            (mech.seed == MEAN) & (mech.mapping == t) & (mech.noise == "both")
        ].set_index(["task", "direction"])
        for d in ("both", "hEL", "hLE"):
            add(
                t + " " + d,
                v.at[("timing", d), "auc"],
                c["timing" if d == "both" else "h"],
            )
        add(t + " weak", v.at[("confirm8", "both"), "delta_auc"], c["weak_delta"])
    return dict(
        final="B3 + U-local" if all(r["passed"] for r in rules) else c["fallback"],
        criteria=rules,
    )


def original():
    # Reuse only a fully covered historical axis.
    rows = []
    panels = pd.read_csv(V6 / "release/panels.csv")
    q = read(ROOT / "lock.json")["devices"]["PSM"]
    a, b = q["start"], q["end"]
    h = np.asarray(labels("PSM"))[a:b] > 0
    for y in YEARS:
        f = old(y) / "scores/PSM.npy"
        seal = read(old(y) / "seal.json")
        assert sha(f) == seal["tasks"]["PSM"]["sha"]
        v = panels[(panels.seed == y) & (panels.task == "PSM")].iloc[0]
        assert v.start <= a and v.end == b
        s = np.load(f, mmap_mode="r")[a - v.start :]
        assert np.array_equal(
            s[:, seal["columns"].index("B3")], np.load(path(y) / "PSM.npz")["Z"]
        )
        x = s[:, seal["columns"].index("T0.raw")].astype(float)
        rows.append(
            dict(
                seed=y,
                domain="PSM",
                model="T0.raw",
                **subset_metrics(np.arange(len(x)), x, h.astype(int), 0, len(x)),
            )
        )
    save("original", avg(rows, ["domain", "model"]))


if __name__ == "__main__":
    validate()
    original()
    lock = read(ROOT / "lock.json")
    decision = criteria(table("paired"), table("mechanisms"))
    write(OUT / "decision.json", decision)
    stats = []
    duration = {}
    shutil.copyfile(ROOT / "lock.json", OUT / "lock.json")
    for y in YEARS:
        for k in ["maps", "seal"]:
            shutil.copyfile(path(y) / (k + ".json"), OUT / f"{y}_{k}.json")
        duration[str(y)] = read(path(y) / "seal.json")["seconds"]
        for t, r in read(path(y) / "maps.json")["records"].items():
            for k in ARMS[1:]:
                s = r[k]
                for i, j in enumerate(("R", "C")):
                    stats.append(
                        dict(
                            seed=y,
                            file=t,
                            arm=k,
                            component=j,
                            n=s["n"],
                            **{
                                x: s[x][i]
                                for x in ("center", "width", "iqr", "floor", "clamped")
                            },
                        )
                    )
    save("statistics", stats)
    files = [ROOT / (k + ".json") for k in ["verified", "query", "replay"]]
    duration.update({f.stem: read(f)["seconds"] for f in files})
    code = {
        f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for f in Path(__file__).parent.iterdir()
        if f.suffix in (".py", ".json")
    }
    write(
        OUT / "identity.json",
        dict(
            parent=CFG["parent"],
            registration=sha(ROOT / "lock.json"),
            seconds=duration,
            elapsed_to_last_job=max(f.stat().st_mtime for f in files) - lock["started"],
            source=code,
        ),
    )
    write(
        OUT / "checksums.json",
        {f.name: sha(f) for f in sorted(OUT.iterdir()) if f.name != "checksums.json"},
    )
    print(decision["final"], duration)
