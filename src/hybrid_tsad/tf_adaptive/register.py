"""Hash and isolate all inputs without opening real labels or evaluating a score."""

import hashlib, time
import torch
from ..tf_five.stream import make, Source
from ..tf_five.numeric import records
from ..lag_masked.interval_relation import ROLES, batch
from .plan import ROOT, SRC, base, read, write, sha, digest, cfg, FIT, SEEDS


class Record:
    def __init__(self, a, domain, index, track):
        self.a = a
        self.id = domain, index
        self.track = track

    def __len__(self):
        return len(self.a)

    def __getitem__(self, s):
        x = self.a[s]
        self.track[sha(x.T.astype("float32").tobytes())] = (*self.id, int(s.start))
        return x


def feed(key):
    track = {}
    fit = [
        [Record(a, d, i, track) for i, a in enumerate(records)]
        for d, records in enumerate(Source().groups["fit"])
    ]
    data = []
    ticks = []
    summaries = []
    h = hashlib.sha256()
    for i in range(1200):
        x, n, keys, meta = make(fit, key, i)
        ticks.extend([track[t] for t in keys if t in track])
        assert len(keys) == (4 if i % 5 < 3 else 2)
        data.append((torch.from_numpy(x), keys))
        h.update(x.tobytes())
        summaries.extend(keys)
    torch.save(data, ROOT / f"{key}.pt")
    return (
        dict(
            sha=h.hexdigest(),
            file=digest(ROOT / f"{key}.pt"),
            unique=len(set(summaries)),
            backgrounds=len(summaries),
            exact_duplicates=len(summaries) - len(set(summaries)),
            real=len(ticks),
        ),
        set(summaries),
        ticks,
    )


def controls(lock, seen):
    ranges = []
    hashes = {}

    def insert(name, start, n, i):
        hashes[name] = []
        for k in i:
            x, _ = batch(start, n, k)
            ids = {sha(t.T.astype("float32").tobytes()) for t in x}
            if name.startswith("v11"):
                assert not ids & seen and len(ids) == n
            seen.update(ids)
            hashes[name].append(sha(x.tobytes()))
        ranges.append([name, start, start + n])

    for tag, (a, n) in {**ROLES, **lock["weak"]}.items():
        for i in range(6):
            insert(
                tag + str(i), a + i * (10000 if tag == "history" else 100000), n, [i]
            )
    for tag, items in lock["timing"].items():
        for j, (a, n) in enumerate(items):
            insert("lag" + tag + str(j), a, n, range(6))
    for name, a, n, size in [
        ("v11weak", 1210000000, 2048, 6),
        ("v11lag", 1310000000, 96, 3),
    ]:
        while any(
            max(s, a + j * 100000) < min(t, a + j * 100000 + n)
            for _, s, t in ranges
            for j in range(size)
        ):
            a += 1000000
        for j in range(size):
            insert(name + str(j), a + 100000 * j, n, [j] if size == 6 else range(6))
    return dict(intervals=ranges, sha=hashes)


def run():
    start = time.time()
    ROOT.mkdir(exist_ok=True, parents=True)
    assert not (ROOT / "lock.json").exists() and cfg() == read(SRC / "plan.json")
    old = base.ROOT
    assert (
        digest(old / "sealed.json")
        == "4c80645074d262b6211b3a8dca73db75e4f60db3c0b88459a995272a86a41d3d"
    )
    assert (
        digest(old / "lock.json")
        == digest(old / "numeric_lock.json")
        == "36f8a6a55fb5928b230dbd7d944f069b53bd3492080bb2b7e0f1032357359db6"
    )
    assert (
        digest(old / "parents.json")
        == "c3f4a2c2b75dccaafa5c5714a4a3ab3929957602fcc12f95a0cc16f813104888"
    )
    l = read(old / "lock.json")
    refs = read(old / "parents.json")
    assets = {}
    for k in SEEDS:
        p = old / f"v9/{k}"
        files = {n: digest(p / n / "final.pt") for n in ("R1", "H1_R1")}
        assert all(files[n] == read(p / n / "done.json")["sha"] for n in files)
        assets[k] = dict(
            files=files,
            **{name: refs[f"{name}/{k}/Z"]["init"] for name in ("C", "D", "Z0")},
            frozen=l["assets"][str(k)],
        )
    assert {name: pair for name, pair, *_ in records()} == l["public"]
    feeds = {}
    keys = []
    times = []
    for seed in FIT:
        feeds[seed], ids, ticks = feed(seed)
        keys.append(ids)
        times.append(ticks)
        print(seed, feeds[seed])
    assert feeds[FIT[1]]["sha"] == l["streams"][str(FIT[1])]["sha"]
    src = Source()
    select = {
        sha(x.T.astype("float32").tobytes())
        for d in range(2)
        for x in src.windows(d, *zip(*src.panel("select", d)), role="select")
    }
    assert not select.intersection(*[keys[0] | keys[1]])

    def overlap(a, b):
        groups = {}
        for d, i, t in b:
            groups.setdefault((d, i), []).append(t)
        return sum(
            any(abs(u - t) < 192 for u in groups.get((d, i), [])) for d, i, t in a
        )

    shared = dict(
        exact=len(keys[0] & keys[1]),
        h0_hits_h1=overlap(*times),
        h1_hits_h0=overlap(*times[::-1]),
        select_exact=0,
    )
    print(shared)
    fresh = controls(l, keys[0] | keys[1])
    write(
        ROOT / "lock.json",
        dict(
            config=cfg(),
            source=feeds,
            assets=assets,
            shared=shared,
            controls=fresh,
            public=l["public"],
            query={n: t["query"] for n, t in l["devices"].items()},
            old=digest(old / "sealed.json"),
            start=start,
            seconds=time.time() - start,
        ),
    )
    print("sealed", digest(ROOT / "lock.json"))


if __name__ == "__main__":
    run()
