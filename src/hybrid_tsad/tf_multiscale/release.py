"""Reproduce the registered decision using unrounded metrics. Export aggregates only."""

import hashlib
import platform
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ..lag_masked.data import digest, write
from .model import CFG, ROOT, STATES, read, code, parent
from .scores import MAIN, TF, DIRECT, COMPACT, PAPER
from .measure import HISTORY, DOMAIN, DOC
from .stats import save, OUT, contrasts


def table(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def summarize():
    pub = table("metrics").pivot(index="model", columns="domain", values="AP")
    pub = pub[["PSM", "SWAT", "SMD", "SKAB"]]
    pub["focus"] = pub[["SMD", "SKAB"]].mean(axis=1)
    ms = table("mechanisms")
    m = ms[ms.level == "system"].set_index(["task", "direction", "model"]).auc
    for task, q in [
        ("timing", "both"),
        ("timing", "hEL"),
        ("timing", "hLE"),
        ("weak", "both"),
        ("weak", "positive"),
        ("weak", "negative"),
    ]:
        col = task if q == "both" else q
        pub[col] = m.sort_index().loc[task, q]
        prev = pd.read_csv(parent.ROOT / "release" / (task + ".csv"))
        prior = prev[(prev.level == "system") & (prev.direction == q)].set_index("mode")
        assert abs(prior.at["TF", "auc"] - pub.loc[TF, col]) < 0.0001
        pub.loc["P", col] = prior.at["P", "auc"]
        old = pd.read_csv(DOC / "preserved_own_read/mechanism_seed.csv")
        old = old[
            (old.kind == "real")
            & (old.seed == 2025)
            & (old.level == "system")
            & (old.task == task)
            & (old.direction == q)
        ].set_index("comparison")
        for key, row in zip(HISTORY, ["DN-Read", "G-M0"]):
            pub.loc[key, col] = old.at[row, "auc"]
    assert pub.notna().all().all()
    save("main", pub.loc[[*PAPER, "P", *HISTORY]].reset_index())
    save("all", pub.reset_index())
    c = []
    for a, b in contrasts():
        v = pub.loc[a] - pub.loc[b]
        c.append(dict(model=a, reference=b, **v.to_dict()))
    save("contrasts", c)
    bridge = pub.loc["bridge"]
    direct = pub.loc["AR16.fixed"]
    shared = pub.loc["AR-MS.fixed"]
    assert (
        np.max(abs((bridge - direct) + (shared - bridge) - (shared - direct))) < 1e-12
    )
    sw = table("swat").set_index("model")
    main = pub.loc[MAIN]
    d = main - pub.loc[TF]
    u = table("unit_ap")
    wins = u.groupby("domain")["delta_" + TF].apply(lambda t: int((t > 0).sum()))
    without = u[(u.domain == "SMD") & (u.file != "machine-3-7")]["delta_" + TF].mean()
    delta = sw.loc[MAIN] - sw.loc[TF]
    gate = CFG["gate"]
    conditions = []

    def check(group, key, value, limit, strict=False):
        conditions.append(
            dict(
                group=group,
                metric=key,
                value=float(value),
                threshold=float(limit),
                comparison=">" if strict else ">=",
                passed=bool(value > limit if strict else value >= limit),
            )
        )

    for k in DOMAIN[:2]:
        check("real", k, d[k], 0, True)
        check("real", k + "_wins", wins[k], gate[k])
    check("real", "focus", d.focus, gate["mean"])
    check("real", "without37", without, 0, True)
    for k in DOMAIN[2:]:
        check("keep", k, d[k], -gate["max_loss"])
    check("keep", "AP_without", delta.AP_without, -gate["max_loss"])
    for k in ["sustained", "other_onsets"]:
        check("keep", k, delta[k], -gate["max_rank_loss"])
    for k in ("timing", "hEL", "hLE"):
        check("keep", k, main[k], gate["timing" if k == "timing" else "h"])
    for k in (DIRECT, COMPACT):
        check("cost", k, main.focus - pub.loc[k, "focus"], 0, True)
    save("criteria", conditions)
    groups = {
        k: all(c["passed"] for c in conditions if c["group"] == k)
        for k in ("real", "keep", "cost")
    }
    write(
        OUT / "decision.json",
        dict(**groups, advance=all(groups.values()), conditions=conditions),
    )
    print(pub.loc[[*PAPER, "P", *HISTORY]], groups)
    ev = table("events")
    old = pd.read_csv(ROOT.parent / "tf_sender_1218_v1/release/events.csv")
    keys = ["domain", "file", "task", "start", "end", "length"]
    matched = ev.merge(old, on=keys, validate="one_to_one", suffixes=("", "_legacy"))
    assert len(matched) == 462 and len(ev[ev.domain == "PSM"]) == 71
    w = table("records").query("model==@TF").groupby(["domain", "file"]).size()
    weights = np.array(
        [1 / (w[d, f] * len(w.loc[d])) for d, f in zip(matched.domain, matched.file)]
    )
    diff = abs(matched["ap_" + TF] - matched.ap_TF * weights)
    rank = abs(matched["rank_" + TF] - matched.whole_TF)
    print("prior weighted event and rank errors", diff.max(), rank.max())
    assert diff.max() < 1e-5 and rank.max() < 1e-3
    assert abs(table("old_own").delta).max() < 1e-4
    return dict(
        events=len(ev), max_weighted_ap_error=diff.max(), max_rank_error=rank.max()
    )


def archive():
    audit = summarize()
    plan = read(ROOT / "plan.json")
    assert plan["code"] == code() and plan["config"] == CFG
    cost = []
    coeff = []
    identity = dict(
        parent=CFG["parent"],
        eval=audit,
        tf=CFG["tf"],
        dn=CFG["dn"],
        p=parent.CONFIG["P_sha"],
        scores=digest(ROOT / "seal.json"),
        python=platform.python_version(),
        pytorch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        files={},
    )

    def include(name):
        path = ROOT / name
        target = OUT / name.replace("/", "_")
        shutil.copyfile(path, target)
        identity["files"][target.name] = digest(path)

    def log(stage, job, n, doc):
        sec = doc["seconds"]
        cost.append(
            dict(
                stage=stage,
                job=job,
                n=n,
                seconds=sec,
                windows_sec=n / sec if n else None,
                peak_bytes=doc.get("peak_bytes"),
            )
        )

    log("checks", "initial", 0, plan)
    for name in (
        "plan",
        "frozen",
        "replay",
        "seal",
        "verify",
        "independent",
        "extra_cost",
        "recheck",
        "controlled",
        "mechanisms",
        "measure",
        "verified",
    ):
        include(name + ".json")
    for name in ("select", "source_fpr"):
        include(name + ".csv")
    frozen = read(ROOT / "frozen.json")
    for k in STATES:
        if k in frozen["sha"]:
            include(k + "/final.json")
            include(k + "/trace.csv")
            meta = read(ROOT / k / "final.json")
            assert meta["sha"] == digest(ROOT / k / "final.pt") == frozen["sha"][k]
            assert meta["config"] == digest(ROOT / "plan.json")
            log("training", k, meta["windows"], meta)
        include(k + "/readout.json")
        doc = read(ROOT / k / "readout.json")
        if k == doc["shared"][0]:
            log(
                "cache",
                " ".join(doc["shared"]),
                9600,
                dict(seconds=doc["cache_seconds"], peak_bytes=doc["peak_bytes"]),
            )
        for q, r in doc["fit"].items():
            log("fit", k + "." + q, 9600, r)
            assert frozen["coeff"][k + "." + q] == r["coefficient"]
            coeff.append(
                dict(
                    model=k + "." + q,
                    **dict(
                        zip(["alpha", "intercept", "own", "joint"], r["coefficient"])
                    ),
                )
            )
    save("coefficients", coeff)
    for k in (
        "frozen",
        "controlled",
        "verify",
        "replay",
        "independent",
        "recheck",
        "extra_cost",
    ):
        log("gpu", k, 0, read(ROOT / (k + ".json")))
    for i in range(4):
        f = read(ROOT / f"public{i}.json")
        include(f"public{i}.json")
        log("public", i, f["n"], f)
    for k in ("mechanisms", "measure"):
        log("cpu", k, 0, read(ROOT / (k + ".json")))
    save("cost", cost)
    df = pd.DataFrame(cost)
    assert df[df.stage == "public"].n.sum() == table("panels").n.sum()
    identity["wall_first_check_to_last_result_seconds"] = (
        max(
            (ROOT / f).stat().st_mtime
            for f in (
                "measure.json",
                "mechanisms.json",
                "independent.json",
                "recheck.json",
                "extra_cost.json",
            )
        )
        - (ROOT / "plan.json").stat().st_mtime
        + plan["seconds"]
    )
    identity["gpu_job_seconds"] = df[df.stage != "cpu"].seconds.sum()
    identity["source"] = {
        p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    write(OUT / "identity.json", identity)
    write(
        OUT / "checksums.json",
        {
            p.name: digest(p)
            for p in sorted(OUT.iterdir())
            if p.suffix in (".csv", ".json") and p.name != "checksums.json"
        },
    )
    print("archived", identity["wall_first_check_to_last_result_seconds"])


if __name__ == "__main__":
    archive()
