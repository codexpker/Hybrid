"""Verify the scored bytes, source calibration, frozen states and published seals again."""

import time
import numpy as np
from .plan import ROOT, OUT, SEEDS, STATES, read, write, digest, base, SRC


def verify():
    t = time.time()
    index = read(OUT / "index.json")
    for target, key in [
        ("lock", "registration"),
        ("trained", "trained"),
        ("raw", "raw"),
        ("sealed", "seal"),
    ]:
        assert digest(ROOT / (target + ".json")) == index[key]
    for key, stamp in index["axes"].items():
        p = ROOT / (key + ".json")
        assert stamp == digest(p) == digest(base.ROOT / p.name)
    docs = read(ROOT / "raw.json")["entries"]
    assert len(docs) == 978
    for r in docs:
        d = ROOT / r["path"]
        assert digest(d / "done.json") == r["receipt"]
        assert (
            digest(d / ("bank.npz" if d.name == "controlled" else "scores.npy"))
            == r["sha"]
        )
        if d.name == "select":
            doc = read(d / "done.json")
            v = np.load(d / "scores.npy")
            assert len(v) == 511
            for key in STATES:
                assert (
                    np.quantile(v, 0.95, axis=0)[doc["names"].index(key)]
                    == doc["cuts"][key]
                )
    for k in SEEDS:
        for m in ("H0", "H1"):
            p = ROOT / f"cache/{k}/{m}"
            assert digest(p / "data.pt") == read(p / "done.json")["sha"]
        for a in read(ROOT / "sealed.json")["shuffle"][str(k)]:
            assert digest(ROOT / f"shuffle/{k}/{a['name']}.npy") == a["sha"]
    for r in read(ROOT / "trained.json"):
        d = ROOT / r["run"]
        assert (
            r == read(d / "done.json")
            and r["sha"] == digest(d / "final.pt")
            and r["trace"] == digest(d / "trace.json")
        )
    for f, sha in index["files"].items():
        assert digest(OUT / f) == sha
    write(
        ROOT / "postcheck.json",
        dict(
            seal=index["seal"],
            jobs=51,
            scores=len(docs),
            axes=6,
            cuts=len(STATES) * len(SEEDS),
            shuffle=201,
            cache=6,
            export=len(index["files"]),
            index=digest(OUT / "index.json"),
            controlled=digest(SRC / "controlled.py"),
            start=t,
            seconds=time.time() - t,
        ),
    )


if __name__ == "__main__":
    verify()
