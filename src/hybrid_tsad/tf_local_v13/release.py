"""Export identities and aggregate research results after all four verification receipts."""

import pandas as pd

from .plan import OUT, ROOT, SEEDS, STATES, digest, prior, read, write
from .real import gate, save


def run():
    seal = gate()
    for name in ["real", "attribution", "controlled", "independent"]:
        assert read(OUT / (name + ".json"))["seal"] == seal
    lock = read(ROOT / "lock.json")
    trained = read(ROOT / "trained.json")
    raw = read(ROOT / "raw.json")
    sealed = read(ROOT / "sealed.json")
    write(OUT / "registration.json", lock)
    write(OUT / "receipts.json", trained)
    traces = []
    weights = []
    cuts = []
    stats = []
    from .train import TRACE as fields

    exposure = []
    for k in SEEDS:
        meta = read(ROOT / f"cache/{k}/done.json")
        assert digest(ROOT / f"cache/{k}/data.pt") == meta["sha"]
        stats.append(meta)
        p = ROOT / f"cache/{k}/exposure.json"
        assert digest(p) == meta["exposure"]
        exposure.append(read(p))
        asset = lock["assets"][str(k)]
        for f, h in asset["prior_files"].items():
            assert digest(prior.ROOT / f) == h
        doc = read(ROOT / f"scores/{k}/select/done.json")
        for name, cut in doc["cuts"].items():
            cuts.append(
                dict(
                    seed=k,
                    name=name,
                    cut=cut,
                    n=doc["n"],
                    independent=doc["checks"][0].get(name),
                )
            )
        for name in STATES:
            row = read(ROOT / f"jobs/{k}/{name}/done.json")
            assert row in trained
            weights.append(
                dict(
                    seed=k,
                    name=name,
                    C=asset["C"],
                    R1=asset["files"]["R1"],
                    L=asset["prior_files"][f"jobs/{k}/Original.11/final.pt"],
                    scale=asset["prior_files"][f"cache/{k}/H0/done.json"],
                    b=meta["b"],
                    median=row["median"],
                    initial=row["initial"],
                    final=row["sha"],
                    parameters=row["params"],
                    fit_sd=row["sd"],
                    cut=doc["cuts"][name],
                )
            )
            p = ROOT / row["run"] / "trace.json"
            assert digest(p) == row["trace"]
            traces.append(
                pd.DataFrame(read(p), columns=fields).assign(seed=k, model=name)
            )
    write(OUT / "cache.json", stats)
    save("weights", weights)
    save("thresholds", cuts)
    t = pd.concat(traces)
    assert len(t) == 18000
    t["active_keep"] = t.grad_keep > 0
    t["clipped"] = t.grad_total > 1
    save("trace", t)
    save(
        "training",
        t.groupby(["seed", "model", "kind"], as_index=False).mean(numeric_only=True),
    )
    assert exposure[0] == exposure[1] == exposure[2]
    save(
        "exposure",
        pd.DataFrame(
            exposure[0],
            columns="source slot k channels phase positive duplicate unchanged near_duplicate".split(),
        ),
    )
    shards = []
    checks = []
    for r in raw["entries"]:
        d = ROOT / r["path"]
        doc = read(d / "done.json")
        j = doc["job"]
        se = r["seams"]
        shards.append(
            dict(
                **{k: v for k, v in r.items() if k != "seams"},
                name=j["name"],
                first=j.get("a"),
                stop=j.get("b"),
                ends=j.get("ends"),
                numeric=j.get("stamp"),
                n=doc.get("n"),
                code=doc["code"],
                edge=max(se[1:], default=None),
                native=se[0] if se else None,
            )
        )
        key = str(j["seed"]) + "/bank" if j["name"] == "controlled" else r["path"]
        checks.append(dict(path=key, **raw["history"][key]))
    save("shards", shards)
    save("history_check", checks)
    attempts = [
        read(p)
        for folder in ["cache", "jobs"]
        for p in sorted((ROOT / folder).glob("**/*.attempt.json"))
    ]
    save("attempts", attempts)
    proc = [read(p) for p in sorted(ROOT.glob("process_*.json"))]
    save("processes", proc)
    costs = []

    def add(stage, rows):
        if rows:
            costs.append(
                dict(
                    stage=stage,
                    n=len(rows),
                    seconds=sum(x["seconds"] for x in rows),
                    start=min(x["start"] for x in rows),
                    stop=max(x["start"] + x["seconds"] for x in rows),
                )
            )

    add("register", [lock])
    for role in ["cache", "jobs"]:
        add(role, [x for x in attempts if x["name"].startswith(role + "/")])
    for role in ["select", "controlled", "real"]:
        add(
            "score_" + role,
            [
                x
                for x in shards
                if x["name"] == role
                or role == "real"
                and x["name"] not in ("select", "controlled")
            ],
        )
    for name in ["real", "controlled", "reproduce", "attribution"]:
        add("process_" + name, [r for r in proc if r["name"] == name])
    save("cost", costs)
    write(
        OUT / "index.json",
        dict(
            seal=seal,
            raw=sealed["raw"],
            trained=sealed["trained"],
            registration=sealed["lock"],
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
