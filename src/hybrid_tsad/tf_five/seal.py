"""Seal every parent before issuing any V10 update. DEV values do not route jobs."""

import torch
import sys, time
import numpy as np
from .plan import (
    ROOT,
    SEEDS,
    PARENTS,
    READ,
    HEAD,
    manifest,
    verify,
    write,
    read,
    digest,
)
from .queue import queue


def lock():
    rows = [read(ROOT / job["run"] / "done.json") for job in manifest()["v9"]]
    verify("v9", rows)
    assert sum(r["completed"] for r in rows) == 19200
    for j in rows:
        d = ROOT / j["run"]
        assert j["sha"] == digest(d / "final.pt") and j["trace"] == digest(
            d / "trace.json"
        )
        assert j["lock"] == digest(ROOT / "lock.json")
        assert len(read(d / "trace.json")) == j["completed"]
    for k in SEEDS:
        r, s, h, t = [
            read(ROOT / f"v9/{k}/{name}/done.json")
            for name in ("R0", "R1", "H1_R0", "H1_R1")
        ]
        for a, b in ((r, s), (h, t)):
            assert a["initial"] == b["initial"] and a["source"] == b["source"]
        np.testing.assert_allclose(r["probes"], s["probes"], atol=3e-5, rtol=3e-5)
    assert len({r["sha"] for r in rows}) == 12
    return rows


def seal():
    out = {}
    pairs = []
    dev = []
    for k in SEEDS:
        for p in PARENTS:
            d = ROOT / f"probe/{p}/{k}"
            doc = read(d / "done.json")
            assert doc["gradient"] == digest(d / "probe.pt") and doc[
                "scores"
            ] == digest(d / "base.pt")
            assert doc["parent"] == p and doc["seed"] == k and doc["eta"] > 0
            dev.append(read(ROOT / f"dev/{p}/{k}/done.json"))
            root = f"{p}/{k}/Z"
            out[root] = dict(
                doc,
                reader_name=READ[p],
                correction=HEAD.get(p),
                source=read(ROOT / "lock.json")["assets"][str(k)],
                units="V6 fixed coordinates; H160 floor 0.05",
            )
        for high, low in [("B", "A"), ("D", "C")]:
            a, b = [out[f"{p}/{k}/Z"] for p in (high, low)]
            assert a["reader"] == b["reader"] and a["value"] == b["value"]

            def load(p, name):
                return torch.load(ROOT / f"probe/{p}/{k}/{name}.pt", weights_only=True)

            x, y = load(high, "base"), load(low, "base")
            differences = {}
            for tag, i, j in [
                ("graph", x["A"], y["A"]),
                ("joint", x["mu"], y["mu"]),
                ("off", x["off"], y["score"]),
                ("rel_grad", load(high, "probe"), load(low, "probe")),
            ]:
                torch.testing.assert_close(i, j, atol=2e-6, rtol=2e-6)
                differences[tag] = float((i - j).abs().max())
            pairs.append(dict(seed=k, pair=high + low, **differences))
    assert len(out) == 15 and all(x["banks"] == dev[0]["banks"] for x in dev)
    write(ROOT / "checks.json", pairs)
    write(ROOT / "dev.json", dev)
    write(ROOT / "parents.json", out)


if __name__ == "__main__":
    if "wait" in sys.argv:
        while not all(
            (ROOT / j["run"] / "done.json").exists() for j in manifest()["v9"]
        ):
            time.sleep(5)
    lock()
    devices = [0, 1, 2, 3]
    for stage in ("dev", "probe"):
        queue(
            stage,
            [dict(run=f"{stage}/{p}/{k}") for k in SEEDS for p in PARENTS],
            devices,
        )
    seal()
    queue("v10", manifest()["v10"], devices)
