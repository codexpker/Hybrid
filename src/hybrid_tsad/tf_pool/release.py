"""Apply the registered engineering choices only to the two new paired seeds."""

import hashlib
import shutil
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .common import ROOT, YEARS, CFG, folder, read, digest, write, base, V3
from .stats import OUT, MEAN, DOMAINS, FOCUS, table, save
from .scores import ALL, TF, PRIMARY


def decision():
    ap = table("metrics").pivot(index=["seed", "model"], columns="domain", values="AP")[
        DOMAINS
    ]
    swat = table("swat").set_index(["seed", "model"])
    ap["focus"] = ap[FOCUS].mean(axis=1)
    ms = table("mechanisms")
    ms = (
        ms[ms.level == "system"]
        .set_index(["seed", "model", "task", "direction"])
        .sort_index()
    )
    for task, name, col in [
        ("timing", "both", "timing"),
        ("timing", "hEL", "hEL"),
        ("timing", "hLE", "hLE"),
        ("historical8", "both", "historical8"),
        ("confirm8", "both", "confirm8"),
        ("confirm8", "positive", "positive"),
        ("confirm8", "negative", "negative"),
        ("confirm6", "both", "confirm6"),
        ("confirm12", "both", "confirm12"),
    ]:
        ap[col] = ms.xs((task, name), level=("task", "direction")).auc
    for k in ("tpr_at", "fpr5", "source_tpr", "source_fpr"):
        ap["confirm_" + k] = ms.xs(("confirm8", "both"), level=("task", "direction"))[k]
    assert not ap.isna().any().any()
    save("all", ap.reset_index())
    save("main", ap.reset_index().loc[lambda d: d.model.isin(PRIMARY)])
    prev = pd.read_csv(V3 / "release/all.csv").set_index("model")
    for m, old in [
        ("B0", "back32"),
        ("A0", "AR-MS.ResMS"),
        (TF, TF),
        ("back16", "back16"),
        ("backOther", "backOther"),
        ("AR16.ResMS", "AR16.ResMS"),
    ]:
        for k in [*DOMAINS, "timing", "hEL", "hLE", "historical8"]:
            assert (
                abs(
                    ap.loc[("2025", m), k]
                    - prev.at[old, "weak" if k == "historical8" else k]
                )
                < 1e-7
            )
    pairs = table("paired_ap").set_index(["seed", "model", "reference", "domain"])
    from .stats import contrasts

    changes = []
    for seed in [*map(str, YEARS), MEAN]:
        a = ap.loc[seed]
        np.testing.assert_allclose(
            a.loc["B2"] - a.loc["B0"],
            (a.loc["B2"] - a.loc["B1"]) + (a.loc["B1"] - a.loc["B0"]),
            atol=1e-14,
        )
        for m, b, v in contrasts({k: a.loc[k] for k in ALL}):
            if b == "self":
                continue
            changes.append(dict(seed=seed, model=m, reference=b, **v.to_dict()))
    save("effects", changes)
    conditions = []

    def check(model, key, v, limit=0, strict=False):
        conditions.append(
            dict(
                model=model,
                metric=key,
                value=float(v),
                threshold=float(limit),
                op=">" if strict else ">=",
                passed=bool(v > limit if strict else v >= limit),
            )
        )

    cfg = CFG["selection"]

    def passed(m):
        return all(t["passed"] for t in conditions if t["model"] == m)

    a = ap.loc[MEAN]
    for m in ("B0", "B1", "B2", "B2-end", "B3"):
        delta = a.loc[m] - a.loc[TF]
        for k, n in zip(FOCUS, cfg["wins"]):
            check(m, k, delta[k], strict=True)
            check(m, k + "_wins", pairs.loc[(MEAN, m, TF, k), "wins"], n)
        check(m, "focus", delta.focus, cfg["min_focus"])
        check(m, "without37", pairs.loc[(MEAN, m, TF, "SMD"), "without37"], strict=True)
        for d in ("PSM", "SWAT"):
            check(m, d, delta[d], -cfg["max_loss"])
        s = swat.loc[(MEAN, m)] - swat.loc[(MEAN, TF)]
        check(m, "AP_without", s.AP_without, -cfg["max_loss"])
        for k in ("sustained", "other_onsets"):
            check(m, k, s[k], -cfg["rank"])
        for k in ("timing", "hEL", "hLE"):
            check(m, k, a.at[m, k], cfg["timing" if k == "timing" else "h"])
        for b in cfg["beat"]:
            check(m, b, a.at[m, "focus"] - a.at[b, "focus"], strict=True)
        for y in ("2026", "2027"):
            check(
                m,
                "focus_" + y,
                ap.at[(y, m), "focus"] - ap.at[(y, TF), "focus"],
                strict=True,
            )
    for y in ("2026", "2027"):
        check(
            "Pool",
            "focus_" + y,
            ap.at[(y, "B2"), "focus"] - ap.at[(y, "B1"), "focus"],
            strict=True,
        )
        check(
            "weak",
            "confirm8_" + y,
            ap.at[(y, "B3"), "confirm8"] - ap.at[(y, "B2"), "confirm8"],
            strict=True,
        )
    for k in FOCUS:
        check("Pool", k, a.at["B2", k] - a.at["B1", k], strict=True)
    for k in ["positive", "negative", "confirm_tpr_at"]:
        check("weak", k, a.at["B3", k] - a.at["B2", k], strict=True)
    check(
        "base", "focus_over_B0", a.at["B2", "focus"] - a.at["B0", "focus"], strict=True
    )
    selected_base = (
        "B2"
        if passed("B2") and passed("Pool") and passed("base")
        else ("B0" if passed("B0") else TF)
    )
    for d in DOMAINS:
        check("cost", d, a.at["B3", d] - a.at["B2", d], -cfg["max_loss"])
    if selected_base != TF:
        check(
            "cost",
            "focus_vs_base",
            a.at["B3", "focus"] - a.at[selected_base, "focus"],
            -cfg["max_loss"],
        )
    full = passed("weak") and passed("B3") and passed("cost")
    save("criteria", conditions)
    choice = dict(
        gates={m: passed(m) for m in sorted(set(c["model"] for c in conditions))},
        base=selected_base,
        selected="B3" if full else selected_base,
        vs_end=float(a.at["B3", "confirm8"] - a.at["B2-end", "confirm8"]),
    )
    write(OUT / "decision.json", choice)
    print(choice)


def archive():
    costs = []
    index = {}
    boot = []
    heads = []
    gamma = []
    times = []

    def log(y, stage, d, windows=0, gpu=True):
        costs.append(
            dict(
                seed=y,
                stage=stage,
                n=windows,
                gpu=gpu,
                seconds=d["seconds"],
                peak_bytes=d.get("peak_bytes"),
            )
        )

    def copy(path, name):
        shutil.copyfile(path, OUT / name)
        return read(path)

    for seed in YEARS:
        p = folder(seed)
        times.append(read(p / "registration.json")["started"])
        info = {}
        if seed != 2025:
            for f in ("ready", "checks"):
                doc = copy(p / (f + ".json"), f"{seed}_{f}.json")
                if f == "ready":
                    log(seed, "extraction and checks", doc)
            for k in CFG["neural"]:
                stem = "Z" if k == "TF" else "final"
                path = p / k / (stem + ".pt")
                state = copy(path.with_suffix(".json"), f"{seed}_{k}.json")
                assert state["sha"] == digest(path)
                info[k] = state["sha"]
                log(seed, k, state, 16000 if k == "TF" else 32000)
                if k != "TF":
                    shutil.copyfile(p / k / "trace.csv", OUT / f"{seed}_{k}_trace.csv")
            assert (
                read(p / "AR16/final.json")["init"]
                == read(p / "AR-MS/final.json")["init"]
            )
        else:
            info = read(V3 / "frozen.json")["sha"].copy()
            info.pop("R16")
            info["TF"] = read(V3 / "plan.json")["config"]["tf"]
        info.update(
            own=CFG["own"][str(seed)]["sha"],
            dn=CFG["dn"][str(seed)]["checkpoint"],
            extracted=digest(base(seed) / "own16.pt"),
        )
        for name in (
            "heads",
            "frozen",
            "controlled",
            "seal",
            "replay",
            "verified",
            "benchmark",
            *[f"public{i}" for i in range(4)],
        ):
            doc = copy(p / (name + ".json"), f"{seed}_{name}.json")
            info[name] = digest(p / (name + ".json"))
            if "seconds" in doc:
                log(seed, name, doc, doc.get("n", 0))
            if name == "benchmark":
                boot.extend(dict(seed=seed, **r) for r in doc["rows"])
            if name == "heads":
                for k, v in doc["weights"].items():
                    heads.append(
                        dict(
                            seed=seed,
                            model=k,
                            **dict(zip(["alpha", "c", "own", "joint"], v)),
                            fitted=k in doc["trace"],
                            seconds=doc["trace"][k]["seconds"]
                            if k in doc["trace"]
                            else 0,
                        )
                    )
                for k, w in doc["weak"].items():
                    gamma.append(
                        dict(
                            seed=seed,
                            model=k,
                            **{
                                f"{flag}_{m}": v
                                for flag in ["before", "after"]
                                for m, v in w[flag].items()
                            },
                        )
                    )
        index[str(seed)] = info
    assert sum(v["fitted"] for v in heads) == 17 and len(gamma) == 6
    for k in ["measure", "mechanisms"]:
        log("joint", k, copy(ROOT / (k + ".json"), k + ".json"), gpu=False)
    save("cost", costs)
    save("inference", boot)
    save("coefficients", heads)
    save("gamma", gamma)
    source = {
        f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for f in Path(__file__).parent.iterdir()
        if f.suffix in (".py", ".cpp", ".json")
    }
    write(
        OUT / "identity.json",
        dict(
            parent=CFG["parent"],
            source=source,
            seeds=index,
            python=platform.python_version(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            elapsed=max(
                (ROOT / (k + ".json")).stat().st_mtime
                for k in ["measure", "mechanisms"]
            )
            - min(times),
            gpu_job_seconds=sum(t["seconds"] for t in costs if t["gpu"]),
        ),
    )
    write(
        OUT / "checksums.json",
        {
            p.name: digest(p)
            for p in sorted(OUT.iterdir())
            if p.suffix in (".csv", ".json") and p.name != "checksums.json"
        },
    )


if __name__ == "__main__":
    decision()
    archive()
