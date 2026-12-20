"""Identity and full interval checks before training. No real outcomes."""

import time

import torch

from ..lag_masked.interval_relation import batch
from ..tf_five.adapt import state_id
from ..tf_five.numeric import records
from .model import Local
from .plan import ROOT, SEEDS, SRC, cfg, digest, prior, read, sha, v12, write

P = prior.ROOT


def run():
    t = time.time()
    assert not (ROOT / "lock.json").exists() and read(SRC / "plan.json") == cfg()
    assert (
        digest(P / "release/index.json")
        == "65c1efac7d2334424d5c1d72f057e332dc02d24a4bf229c6f9509fe321d2da59"
    )
    index = read(P / "release/index.json")
    for name, key in [
        ("lock", "registration"),
        ("raw", "raw"),
        ("trained", "trained"),
        ("sealed", "seal"),
    ]:
        assert digest(P / (name + ".json")) == index[key]
    old = read(P / "lock.json")
    assert old["public"] == {n: pos for n, pos, *_ in records()}
    inputs = set()
    assets = {}
    for key, meta in old["source"].items():
        p = P / (key + ".pt")
        assert digest(p) == meta["file"]
        stream = torch.load(p, weights_only=True, map_location="cpu")
        ids = [h for x, ls in stream for h in ls]
        assert len(set(ids)) == meta["unique"]
        inputs.update(ids)
        if key == "91220001":
            fit = [ls for x, ls in stream]
    receipts = read(P / "trained.json")
    for k in SEEDS:
        files = [f"cache/{k}/H0/{x}" for x in ["data.pt", "done.json"]]
        for state in ("Original.11", "Fixed.11", "Adaptive.11", "Adaptive"):
            q = f"jobs/{k}/{state}"
            row = read(P / q / "done.json")
            assert row in receipts and row["sha"] == digest(P / q / "final.pt")
            files.extend([q + "/done.json", q + "/final.pt"])
        meta = read(P / files[1])
        assert (
            meta["sha"] == digest(P / files[0])
            and meta["source"] == old["source"]["91220001"]["sha"]
            and meta["frozen"] == old["assets"][str(k)]["C"]
        )
        assert meta["registration"] == index["registration"]
        x = torch.load(P / files[0], weights_only=True, map_location="cpu")
        assert len(x) == 1200 and all(
            list(b[-1]) == list(z) for b, z in zip(x, fit, strict=True)
        )
        assets[k] = dict(
            **old["assets"][str(k)], prior_files={f: digest(P / f) for f in files}
        )
    ranges = old["controls"]["intervals"].copy()
    for name, a, b in ranges:
        for p, h in enumerate(old["controls"]["sha"][name]):
            i = p if len(old["controls"]["sha"][name]) == 6 else int(name[-1])
            x, _ = batch(a, b - a, i)
            assert sha(x.tobytes()) == h, name
            inputs.update(sha(s.T.astype("float32").tobytes()) for s in x)
    root = v12.ROOT
    assert (
        digest(root / "release/index.json")
        == "3c7654cb14b4e5f27c823fc0f6468233fdeec1b70ba26c75a323ec02ae8425d8"
    )
    idx = read(root / "release/index.json")
    for token, label in [
        ("lock", "registration"),
        ("trained", "trained"),
        ("sealed", "seal"),
        ("raw", "raw"),
    ]:
        assert digest(root / (token + ".json")) == idx[label]
    lock = read(root / "lock.json")
    assert lock["prior"] == index
    for k in SEEDS:
        for state in [v12.T, v12.GP]:
            folder = root / f"jobs/{k}/{state}"
            r = read(folder / "done.json")
            assert (
                r in read(root / "trained.json")
                and digest(folder / "final.pt") == r["sha"]
            )
        assert read(root / f"cache/{k}/done.json")["lock"] == idx["registration"]
        assets[k]["initial"] = state_id(Local(k))
    for kind, record in lock["bank"].items():
        for j, hs in enumerate(record["hashes"]):
            a = record["start"] + 100000 * j
            ranges.append(["v12" + kind + str(j), a, a + record["n"]])
            for m, h in enumerate(hs):
                x, _ = batch(a, record["n"], j if len(hs) == 1 else m)
                assert sha(x.tobytes()) == h
                inputs.update(sha(s.T.astype("float32").tobytes()) for s in x)
    new = {}
    for name, first, n, size in [
        ("weak", 1610000000, 2048, 6),
        ("lag", 1710000000, 96, 3),
    ]:
        a = first
        while True:
            if any(
                max(s, a + j * 100000) < min(t, a + j * 100000 + n)
                for _, s, t in ranges
                for j in range(size)
            ):
                a += 1000000
                continue
            got = set()
            hashes = []
            for j in range(size):
                hs = []
                for k in [j] if size == 6 else range(6):
                    x, _ = batch(a + j * 100000, n, k)
                    hs.append(sha(x.tobytes()))
                    got.update(sha(s.T.astype("float32").tobytes()) for s in x)
                hashes.append(hs)
            if not inputs & got and len(got) == n * sum(map(len, hashes)):
                break
            a += 1000000
        inputs.update(got)
        for j in range(size):
            ranges.append([name + str(j), a + j * 100000, a + j * 100000 + n])
        new[name] = dict(start=a, n=n, hashes=hashes, unique=len(got))
    write(
        ROOT / "lock.json",
        dict(
            config=cfg(),
            prior=index,
            v12=idx,
            code={p.name: digest(p) for p in SRC.glob("*.py")},
            assets=assets,
            fit=old["source"]["91220001"],
            overlap=old["shared"],
            intervals=ranges,
            bank=new,
            start=t,
            seconds=time.time() - t,
        ),
    )
    print(digest(ROOT / "lock.json"), new)


if __name__ == "__main__":
    run()
