"""Export aggregate tables, provenance digests and costs only. No weights or traces of inputs."""

import pandas as pd
from .plan import ROOT, OUT, SEEDS, STATES, ORDER, read, write, digest
from .real import gate, save


def run():
    stamp = gate()
    for f in ("independent", "real", "attribution", "controlled"):
        assert read(OUT / (f + ".json"))["seal"] == stamp
    lock = read(ROOT / "lock.json")
    write(OUT / "registration.json", lock)
    write(OUT / "precheck.json", {k: read(ROOT / f"pre{k}.json") for k in SEEDS})
    write(
        OUT / "verification.json",
        {k: read(ROOT / f"verification{k}.json") for k in SEEDS},
    )
    trained = read(ROOT / "trained.json")
    write(OUT / "receipts.json", trained)
    logs = {"H0": [], "H1": []}
    for job in trained:
        role = job["kind"]
        rows = read(ROOT / job["run"] / "trace.json")
        fields = ["step", "kind", "loss", "grad"] + (
            ["pairs", "fallback", "L9", "cross", "penalty", *ORDER]
            if role == "H0"
            else ["abs_delta", "abs_raw", "tanh95"]
        )
        logs[role].append(
            pd.DataFrame(rows, columns=fields).assign(
                seed=job["seed"], model=job["name"]
            )
        )
    for role, t in logs.items():
        x = pd.concat(t)
        save("trace_" + role, x)
        keys = ["seed", "model", "kind"]
        x["clipped"] = x.grad > 1
        save("task_" + role, x.groupby(keys, as_index=False).mean())
    raw = read(ROOT / "raw.json")
    sealed = read(ROOT / "sealed.json")
    save(
        "shuffle",
        [dict(seed=k, **t) for k, lst in sealed["shuffle"].items() for t in lst],
    )
    stats = {}
    cuts = []
    assets = []
    for k in SEEDS:
        stats[k] = read(ROOT / f"cache/{k}/H0/done.json")
        d = read(ROOT / f"scores/{k}/select/done.json")
        for name in d["names"]:
            cuts.append(
                dict(
                    seed=k,
                    model=name,
                    cut=d["cuts"][name],
                    n=d["n"],
                    max_diff=d["checks"][0].get(name),
                )
            )
        for name in STATES:
            row, flag = name.split(".")
            r = lock["assets"][str(k)]
            w0 = (
                read(ROOT / f"jobs/{k}/{row}/done.json")["sha"]
                if row in ["Adaptive", "Global"]
                else row
            )
            w1 = (
                "off"
                if flag == "off"
                else r["files"]["H1_R1"]
                if name == "Original.00"
                else read(ROOT / f"jobs/{k}/{name}/done.json")["sha"]
            )
            assets.append(
                dict(
                    seed=k,
                    model=name,
                    parent=r["C"],
                    reader=r["files"]["R1"],
                    scale=digest(ROOT / f"cache/{k}/H0/done.json"),
                    gate=w0,
                    head=w1,
                    cut=d["cuts"][name],
                )
            )
    save("weights", assets)
    save("thresholds", cuts)
    write(OUT / "statistics.json", stats)
    attempts = [
        read(p)
        for folder in ["jobs", "cache"]
        for p in sorted((ROOT / folder).glob("*/*/*.attempt.json"))
    ]
    save("attempts", attempts)
    shards = []
    for row in raw["entries"]:
        d = ROOT / row["path"]
        assert digest(d / "done.json") == row["receipt"]
        m = read(d / "done.json")
        j = m["job"]
        shards.append(
            dict(
                **{k: v for k, v in row.items() if k != "seams"},
                seam=max(row["seams"], default=None),
                name=j["name"],
                n=m.get("n"),
                first=j.get("a"),
                stop=j.get("b"),
                ends=j.get("ends"),
                numeric=j.get("stamp"),
            )
        )
    save("shards", shards)
    save("history_check", [dict(path=k, **v) for k, v in raw["history"].items()])
    cost = []

    def add(name, items):
        cost.append(
            dict(
                stage=name,
                jobs=len(items),
                seconds=sum(i["seconds"] for i in items),
                start=min(i["start"] for i in items),
                stop=max(i["start"] + i["seconds"] for i in items),
            )
        )

    add("register", [dict(start=lock["start"], seconds=lock["seconds"])])
    pre = read(OUT / "precheck.json")
    cost.append(
        dict(stage="tests", jobs=3, seconds=sum(a["seconds"] for a in pre.values()))
    )
    for a in ["cache", "jobs"]:
        add(a, [t for t in attempts if t["name"].startswith(a + "/")])
    for a in ["select", "controlled", "real"]:
        add(
            "score_" + a,
            [
                t
                for t in shards
                if t["name"] == a
                or (a == "real" and t["name"] not in ("select", "controlled"))
            ],
        )
    for a in ["real", "controlled", "attribution", "independent"]:
        add("eval_" + a, [read(OUT / (a + ".json"))])
    add("permute_and_VUS", [read(ROOT / f"verification{k}.json") for k in SEEDS])
    save("cost", cost)
    proc = [read(p) for p in sorted(ROOT.glob("process_*.json"))]
    if proc:
        save("processes", proc)
    assert len(assets) == 60 and len(shards) == 978 and len(trained) == 51
    write(
        OUT / "index.json",
        dict(
            seal=stamp,
            raw=sealed["raw"],
            trained=sealed["trained"],
            registration=digest(ROOT / "lock.json"),
            axes=raw["axes"],
            files={
                p.name: digest(p)
                for p in sorted(OUT.iterdir())
                if p.name != "index.json"
            },
        ),
    )


if __name__ == "__main__":
    run()
