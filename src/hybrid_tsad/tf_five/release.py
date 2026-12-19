"""Publish aggregate evidence only. No raw windows, device scores, pickles or local paths."""

import numpy as np
import pandas as pd
from .plan import ROOT, SEEDS, ARMS, PARENTS, read, write, manifest, verify, digest
from .real import OUT, gate, save, domain, axis, get_scores, combine
from .effects import factors


def evidence():
    lock = read(ROOT / "lock.json")
    assert digest(ROOT / "numeric_lock.json") == digest(ROOT / "lock.json")
    # Exclude candidate source coordinates. Never export scores or windows.
    write(
        OUT / "registration.json",
        dict(
            {k: v for k, v in lock.items() if k != "dev"},
            sha=digest(ROOT / "lock.json"),
            dev={k: v for k, v in lock["dev"].items() if k != "indices"},
        ),
    )
    slots = []
    from .register import Pool

    for arm in ARMS:
        groups = read(ROOT / "slots" / arm / "done.json")["groups"]
        assert sum(x["slots"] for x in groups.values()) == 32000
        for i, x in groups.items():
            label = (["TEP", "HAI"] if arm == "S" else Pool(arm.split("-")[0]).names)[
                int(i)
            ]
            slots.append(dict(arm=arm, index=i, name=label, **x))
    save("slots", slots)
    isolation = []
    for name, x in lock["devices"].items():
        a, b = x["query"]
        end = lock["public"][name][1]
        isolation.append(
            dict(
                name=name,
                first=x["lo"],
                last=x["hi"],
                query=a,
                stop=b,
                extra=b - end,
                footprint_start=a - 191,
                gap=x["gap"],
                count=x["count"],
                distinct=x["unique"],
            )
        )
    assert len(isolation) == 29 and sum(t["extra"] for t in isolation) == 2652
    save("isolation", isolation)
    params = read(ROOT / "parents.json")
    write(OUT / "parents.json", params)
    write(
        OUT / "precheck.json",
        dict(
            off=read(ROOT / "checks.json"),
            **{str(k): read(ROOT / f"check{k}.json") for k in SEEDS},
        ),
    )
    save(
        "dev",
        [
            dict(parent=j["parent"], seed=j["seed"], **j["results"])
            for j in read(ROOT / "dev.json")
        ],
    )
    parents = []
    for key, v in params.items():
        a = np.asarray(v["probes"])
        parents.append(
            dict(
                model=key,
                reader=v["reader"],
                head=v["head"],
                full=v["init"],
                value=v["value"],
                frozen=v["identity"]["frozen"],
                eta=v["eta"],
                fallback=v["fallback"],
                J=np.median(a[:, 1]),
                rel=np.median(a[:, 2]),
                cosine=a[:, 3].mean(),
            )
        )
    save("identity", parents)
    receipt = []
    grad = []
    movement = []
    devices = []
    index = []
    for key, v in params.items():
        index.append(
            dict(
                model=key,
                init=key,
                graph=v["reader"],
                head=v["head"],
                source=v["source"]["heads"],
                hash_type="reader tensors",
                frozen=v["identity"]["frozen"],
            )
        )
    for stage in ("v9", "v10"):
        results = []
        for job in manifest()[stage]:
            name = job["run"]
            d = ROOT / name
            t = read(d / "done.json")
            results.append(t)
            assert (
                digest(d / "final.pt") == t["sha"]
                and digest(d / "trace.json") == t["trace"]
            )
            a = np.asarray(read(d / "trace.json"))
            assert (
                np.array_equal(a[:, 0], np.arange(1, job["steps"] + 1))
                and np.isfinite(a).all()
            )
            if stage == "v10":
                p = params[t["init"]]
                index.append(
                    dict(
                        model=name,
                        init=t["init"],
                        graph=t["sha"],
                        head=p["head"],
                        source=p["source"]["heads"],
                        hash_type="reader checkpoint",
                        frozen=t["identity"]["frozen"],
                    )
                )
                assert (
                    t["reset"]
                    and p["identity"] == t["identity"]
                    and p["eta"] == t["ratio"]
                    and p["init"] == t["parent_sha"]
                )
                for gid, detail in t.get("per_device", {}).items():
                    label = next(
                        x["name"]
                        for x in slots
                        if x["arm"] == "SMD-U" and x["index"] == gid
                    )
                    devices.append(
                        dict(
                            run=name,
                            name=label,
                            **dict(
                                zip(
                                    [
                                        "e0",
                                        "earlier",
                                        "later",
                                        "positions",
                                        "zero",
                                        "band0",
                                        "band1",
                                        "band2",
                                        "band3",
                                    ],
                                    detail,
                                )
                            ),
                        )
                    )
            for step, snap in t["snapshots"].items():
                assert snap["frozen"] == t["identity"]["frozen"]
                movement.append(
                    dict(
                        run=name,
                        step=int(step),
                        **{k: v for k, v in snap.items() if k != "graph"},
                        **snap.get("graph", {}),
                    )
                )
            for i, kind in enumerate(manifest()["J"]):
                b = a[a[:, 3] == i]
                assert len(b) == len(a) // 5
                r = dict(
                    stage=stage,
                    run=name,
                    task=kind,
                    updates=len(b),
                    loss=b[:, 1].mean(),
                    grad=b[:, 2].mean(),
                    clipped=(b[:, 2] > 1).mean(),
                )
                if b.shape[1] >= 9:
                    r.update(
                        first_loss=b[:, 4].mean(),
                        second_loss=b[:, 5].mean(),
                        first_norm=b[:, 6].mean(),
                        second_norm=b[:, 7].mean(),
                        first_nonzero=(b[:, 6] > 0).mean(),
                        second_nonzero=(b[:, 7] > 0).mean(),
                        cosine=b[:, 8].mean() if np.any(b[:, 7]) else np.nan,
                        negative=(b[:, 8] < 0).mean() if np.any(b[:, 7]) else np.nan,
                    )
                if stage == "v10":
                    r.update(
                        zip(
                            [
                                "e0",
                                "earlier",
                                "later",
                                "positions",
                                "zero",
                                "band0",
                                "band1",
                                "band2",
                                "band3",
                            ],
                            b[:, 9:].mean(0),
                        )
                    )
                grad.append(r)
            receipt.append(
                dict(
                    stage=stage,
                    run=name,
                    init=t["init"],
                    steps=t["completed"],
                    sha=t["sha"],
                    trace=t["trace"],
                    start=t["started"],
                    end=t["finished"],
                    seconds=t["seconds"],
                    peak_bytes=t["peak"],
                    reloaded=t["reloaded"],
                    ratio=t.get("ratio"),
                    source=t["source"],
                    auxiliary=t.get("auxiliary"),
                    updated=t["snapshots"][str(t["steps"])]["norm"],
                )
            )
        verify(stage, results)
        write(OUT / f"{stage}_receipts.json", results)
    assert len(receipt) == 57 and sum(t["steps"] for t in receipt) == 109200
    assert len(index) == len({r["model"] for r in index}) == 60 and len(devices) == 420
    save("updates", receipt)
    save("gradient", grad)
    save("movement", movement)
    save("weights", index)
    save("relation", devices)
    attempts = [read(f) for f in sorted(ROOT.rglob("*.attempt.json"))]
    save("attempts", attempts)


def scoring():
    repairs = []
    score = []
    runs = []
    seams = []
    selection = []
    for entry in read(ROOT / "sealed.json")["entries"]:
        doc = read(ROOT / entry["path"] / "done.json")
        if "repair" in doc:
            repairs.append(dict(seed=entry["seed"], **doc["repair"]))
        score.append(
            dict(
                **entry,
                start=doc["start"],
                n=doc.get("n"),
                seam=max(doc.get("seams", [0])),
            )
        )
        if "checks" in doc:
            assert len(doc["checks"]) == 2 and all(len(q) == 20 for q in doc["checks"])
            for name, cut in doc["cuts"].items():
                selection.append(
                    dict(
                        seed=entry["seed"],
                        model=name,
                        cut=cut,
                        first=max(q.get(name, np.nan) for q in doc["checks"]),
                    )
                )
    save("thresholds", selection)
    save("shards", score)
    if repairs:
        save("repairs", repairs)
    receipt = read_table("updates").to_dict("records")
    params = read(ROOT / "parents.json")
    save("processes", [read(p) for p in sorted((ROOT / "process").glob("*.json"))])
    save(
        "reload",
        [
            dict(task=k, maximum=v)
            for k, v in read(ROOT / "sealed.json")["reload"].items()
        ],
    )
    save(
        "banks",
        [
            dict(
                seed=k,
                axis=m,
                name=t,
                file=rec["file"],
                start=rec["lo"],
                stop=rec["hi"],
                n=rec["hi"] - rec["lo"],
            )
            for k in SEEDS
            for m in ("public", "query")
            for t, rec in axis(k, m).items()
        ],
    )
    for k in SEEDS:
        for name, r in axis(k, "public").items():
            t = get_scores(
                r, ["diag." + f for f in ("valid", "movable", "changed", "permute")]
            )
            v, m, c = t[:, :3].sum(0)
            assert c <= m <= v
            seams.append(
                dict(
                    seed=k,
                    name=name,
                    domain=domain(name),
                    valid=v,
                    movable=m,
                    changed=c,
                    permutation=t[:, 3].max(),
                )
            )
    save("alignment", seams)
    for tag in ("v9", "v10", "dev", "probe", "score"):
        if tag == "score":
            s = score
        elif tag in ("dev", "probe"):
            s = [
                dict(start=None, seconds=t["elapsed"])
                for t in (
                    params.values() if tag == "probe" else read(ROOT / "dev.json")
                )
            ]
        else:
            s = [r for r in receipt if r["stage"] == tag]
        runs.append(
            dict(
                stage=tag,
                jobs=len(s),
                gpu_seconds=sum(t["seconds"] for t in s),
                wall=max(t["start"] + t["seconds"] for t in s)
                - min(t["start"] for t in s)
                if s[0]["start"]
                else None,
            )
        )
    if repairs:
        runs.append(
            dict(
                stage="time_repair",
                jobs=len(repairs),
                gpu_seconds=sum(t["seconds"] for t in repairs),
                wall=max(t["start"] + t["seconds"] for t in repairs)
                - min(t["start"] for t in repairs),
            )
        )
    save("cost", runs)


def read_table(file):
    return pd.read_csv(
        OUT / (file + ".csv"), dtype={"seed": str}, float_precision="round_trip"
    )


def analysis():
    unit = read_table("units")
    outcome = []
    paired = []
    for (mode, k, d), g in unit[unit.domain.isin(["SMD", "SKAB"])].groupby(
        ["panel", "seed", "domain"]
    ):
        df = g.pivot(index="file", columns="model", values="AP")
        assert len(df) == (28 if d == "SMD" else 33)

        def summarize(name, diff, lagging=np.nan):
            best = diff.idxmax()
            worst = diff.idxmin()
            row = dict(panel=mode, seed=k, domain=d, contrast=name)
            outcome.append(
                dict(
                    **row,
                    mean=diff.mean(),
                    median=diff.median(),
                    wins=(diff > 0).sum(),
                    equal=(diff == 0).sum(),
                    behind_both=lagging,
                    best=best,
                    gain=diff.max(),
                    worst=worst,
                    loss=diff.min(),
                    trim=diff.drop(best).mean() if diff.max() > 0 else diff.mean(),
                    without37=diff.drop("machine-3-7", errors="ignore").mean(),
                )
            )
            paired.extend(dict(**row, file=t, delta=x) for t, x in diff.items())

        z = {p: df[p + ".Z"] for p in PARENTS}
        for key, v in factors(z).items():
            lagging = np.nan
            if mode == "public" and key.endswith("-Z0"):
                p = key[0]
                lagging = (
                    (z[p] < df["own"])
                    & (z[p] < df["joint." + {"B": "A", "D": "C"}.get(p, p) + ".Z"])
                ).sum()
            summarize(key, v, lagging)
        if mode == "public":
            summarize(
                "Z0-self",
                z["Z0"] - z["Z0"],
                ((z["Z0"] < df.own) & (z["Z0"] < df["joint.Z0.Z"])).sum(),
            )
        else:
            u = {p: df[p + ".SMD-U"] for p in PARENTS}
            s = {p: df[p + ".S"] for p in PARENTS}
            for ref, v in [("S", s), ("Z", z)]:
                diffs = {p: u[p] - v[p] for p in PARENTS}
                for p, x in {**diffs, **factors(diffs)}.items():
                    summarize("U-" + ref + "/" + p, x)
    save("coverage", outcome)
    save("unit_delta", paired)
    ev = read_table("events")
    keys = ["panel", "domain", "model"]
    detail = []
    for (mode, d, m, k), g in ev.groupby([*keys, "seed"]):
        for name, h in [
            ("all", g),
            ("others", g[~g.major]),
            ("longest", g[g.major]),
        ] + list(g.groupby("bucket")):
            if len(h) == 0:
                continue
            row = dict(
                panel=mode,
                domain=d,
                model=m,
                seed=int(k),
                group=name,
                events=len(h),
                points=h.length.sum(),
                alarms=h.alarms.sum(),
                recovery_n=h.recovery_n.sum(),
            )
            for field in ("ap", "early", "mid", "late"):
                row[field] = h[field].sum()
            for field in (
                "rank",
                "onset",
                "sustain",
                "after192",
                "normal_pct",
                "onset_pct",
                "sustain_pct",
                "hit",
                "on_hit",
                "late_hit",
                "recovery",
                "recovery_pct",
                "recovery_fpr",
                "initial",
                "longest",
            ):
                row[field] = h[field].mean()
            detail.append(row)
    save("event_groups", combine(pd.DataFrame(detail), [*keys, "group"]))
    ph = read_table("phases")
    phase = (
        ph.groupby([*keys, "seed", "phase", "file"], as_index=False)[
            ["normal_pct", "over", "ap"]
        ]
        .mean()
        .groupby([*keys, "seed", "phase"], as_index=False)
        .mean(numeric_only=True)
    )
    phase.seed = phase.seed.astype(int)
    save("phase_groups", combine(phase, [*keys, "phase"]))


def main():
    stamp = gate()
    for name in ("real", "controlled"):
        assert read(OUT / (name + ".json"))["seal"] == stamp
    from .dominance import report

    report()
    evidence()
    scoring()
    analysis()
    write(
        OUT / "index.json",
        dict(
            seal=stamp,
            trained=digest(ROOT / "trained.json"),
            files={
                p.name: digest(p)
                for p in sorted(OUT.iterdir())
                if p.name != "index.json"
            },
        ),
    )


if __name__ == "__main__":
    main()
