import json, hashlib, os
from itertools import product
from collections import Counter
from pathlib import Path

ROOT = Path("results/tf_five_1219_v9v10")
SRC = Path(__file__).parent
PARENTS = ("Z0", "A", "B", "C", "D")
SEEDS = (2025, 2026, 2027)
ARMS = ("S", "PSM-U", "SMD-U")
WIDTH = {"PSM": 64629, "SMD": 439946}
READ = {"Z0": None, "A": "R0", "B": "R0", "C": "R1", "D": "R1"}
HEAD = {"B": "H1_R0", "D": "H1_R1"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    return sha(Path(p).read_bytes())


def read(p):
    return json.loads(Path(p).read_bytes())


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    t = p.with_suffix(".%s.tmp" % os.getpid())
    t.write_bytes(
        (json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode()
    )
    os.replace(t, p)


def manifest():
    v9 = [
        dict(
            run=f"v9/{k}/{a}",
            seed=k,
            phase=a,
            init=f"Z0/{k}/Z" if a.startswith("R") else f"v9/{k}/R{a[-1]}",
            steps=n,
        )
        for a, n in [("R0", 2000), ("R1", 2000), ("H1_R0", 1200), ("H1_R1", 1200)]
        for k in SEEDS
    ]
    jobs = [
        dict(parent=p, seed=k, arm=a, steps=2000, init=f"{p}/{k}/Z", run=f"{p}/{k}/{a}")
        for k, a, p in product(SEEDS, ARMS, PARENTS)
    ]
    q = [
        dict(
            parent=p,
            seed=k,
            domain=d,
            state=a,
            model=f"{p}/{k}/{d + '-U' if a == 'U' else a}",
            n=WIDTH[d],
        )
        for p, k, d, a in product(PARENTS, SEEDS, WIDTH, ("Z", "S", "U"))
    ]
    assert len(jobs) + len(v9) == 57 and sum(j["steps"] for j in jobs + v9) == 109200
    assert len(q) == 90 and len(set(t["model"] for t in q)) == 60
    assert Counter(j["parent"] for j in jobs) == Counter(dict.fromkeys(PARENTS, 9))
    return dict(
        base="f0e7bfc76e66a22d37a56fa75bb91fb590216546",
        candidate="D",
        development=2025,
        main=[2026, 2027],
        roots=[
            dict(parent=p, seed=k, reader=READ[p], correction=HEAD.get(p))
            for p, k in product(PARENTS, SEEDS)
        ],
        v9=v9,
        v10=jobs,
        query=q,
        streams=dict(
            reader=91219001,
            head=91219002,
            dev=[91219011, 91219012, 91219013],
            new=[91219021, 91219022],
            replay=91219031,
        ),
        adamw=dict(
            reader=0.0001,
            head=0.001,
            graph=0.00003,
            decay=0.0001,
            clip=1,
            precision="FP32",
            probes=20,
        ),
        scales=[4, 8, 16],
        J=["TEP", "HAI", "weak", "timing", "coordination"],
        lambda_rule="median(P)/median(J)",
        eta_rule="median(J)/median(source Lrel)",
        normal_per_domain=8,
        micro=4,
        slots=32000,
        select=511,
        quantile=0.95,
        public=[67, 462, 1253722],
        draws=1000,
        block=1024,
        contrasts=["A-Z0", "B-A", "C-A", "D-C", "D-B", "D-Z0", "D-C-B+A"],
        panels=["Z", "S", "U", "U-S", "U-Z"],
        off=["B:A", "D:C"],
        load_labels="after all trained and scored",
    )


def verify(kind, actual):
    expected = manifest()[kind]

    def keys(rows):
        return Counter(tuple(r[k] for k in expected[0]) for r in rows)

    assert keys(expected) == keys(actual), kind


def tests():
    for k in ["v9", "v10", "query"]:
        x = manifest()[k]
        verify(k, x)
        for rows in [
            x[1:],
            x + x[:1],
            [t for t in x if t.get("parent") != "A" and k != "v9"],
            [dict(x[0], **({"n": 64628} if k == "query" else {"init": "wrong"}))]
            + x[1:],
            x[:-1]
            + [
                dict(
                    x[-1],
                    **({"model": "D/2027/PSM-U"} if k == "query" else {"steps": 1}),
                )
            ],
        ]:
            try:
                verify(k, rows)
            except AssertionError:
                continue
            raise AssertionError("invalid manifest accepted")


if __name__ == "__main__":
    tests()
    print("57 jobs, 109200 updates, 90 QUERY rows. Negative tests passed.")
    write(SRC / "plan.json", manifest())
