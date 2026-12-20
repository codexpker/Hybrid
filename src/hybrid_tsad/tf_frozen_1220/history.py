"""Read immutable score ledgers and past-only numeric schedules. No label calls."""

import time
import numpy as np
from .freeze import p, D, SRC, real, ALL, MODELS, SEAL, files
from ..tf_five.numeric import INPUT


def quantile(x):
    assert x.dtype == np.float32
    return np.quantile(x, 0.95, axis=0, method="linear").tolist()


def schedules():
    out = {}
    pub = real.axis(2025, "public")
    query = real.axis(2025, "query")
    assert len(query) == 29
    for d, n in p.base.WIDTH.items():
        assert (
            sum(r["hi"] - r["lo"] for t, r in query.items() if real.domain(t) == d) == n
        )
    for t, r in query.items():
        a = INPUT / t
        info = p.read(a / "identity.json")
        assert p.digest(a / "plan.npz") == info["plan"]
        u = np.unique(np.load(a / "plan.npz")["u"])
        assert u[0] >= pub[t]["lo"] and u[-1] < min(pub[t]["hi"], r["lo"] - 191)
        assert [r["lo"], r["hi"]] == info["panels"]["query"]
        ends = u[np.linspace(0, len(u) - 1, 511, dtype=int)]
        assert len(np.unique(ends)) == 511
        out[t] = dict(
            n=len(u),
            first=int(u.min()),
            last=int(u.max()),
            gap=int(r["lo"] - 191 - u.max() - 1),
            query=r["hi"] - r["lo"],
            tail=r["hi"] - pub[t]["hi"],
            plan=info["plan"],
            chosen=p.sha(ends.tobytes()),
            ends=ends,
        )
    return out


def bank():
    start = time.time()
    assert not (D / "sealed.json").exists()
    schedule = schedules()
    weak = {}
    cuts = {}
    old = p.prior.ROOT
    v = p.read(old / "raw.json")
    assert p.digest(old / "raw.json") == p.read(old / "sealed.json")["raw"]
    ledger = {r["path"]: r for r in v["entries"]}

    def read(f):
        d = old / f
        assert p.digest(d / "done.json") == ledger[f]["receipt"]
        m = p.read(d / "done.json")
        assert p.digest(d / "scores.npy") == m["sha"] == ledger[f]["sha"]
        x = np.load(d / "scores.npy")
        return x[:, [m["names"].index(n) for n in ALL[:4]]]

    a = np.load(D / "inputs.npz")
    err = []
    for k in p.SEEDS:
        sel = f"scores/{k}/select"
        selected = read(sel)
        both = p.read(p.ROOT / sel / "done.json")
        values = np.load(p.ROOT / sel / "scores.npy")
        assert len(selected) == len(values) == 511
        assert p.digest(p.ROOT / sel / "scores.npy") == both["sha"]
        own = values[:, [both["names"].index(n) for n in MODELS]]
        assert np.array_equal(selected[:, 2:], own[:, :2])
        source = dict(zip(ALL, quantile(np.column_stack((selected[:, :2], own)))))
        assert all(source[n] == real.cutoffs(k, n)[0] for n in MODELS)
        if k == 2025:
            weak["select"] = selected[:, :2]
        assert np.array_equal(weak["select"], selected[:, :2])
        rows = {}
        for t, r in real.axis(k, "public").items():
            assert r == p.read(old / f"public_{k}.json")[t]
            x = np.concatenate([read(f)[i:j] for f, i, j in r["parts"]])
            assert len(x) == r["hi"] - r["lo"] and np.isfinite(x).all()
            if k == 2025:
                weak[t] = x[:, :2]
            assert np.array_equal(x[:, :2], weak[t]), (k, t)
            if "s" + t in a:
                m = a["m" + t]
                e = m[m[:, 8] >= 0, 0].astype(int) - r["lo"]
                if (e >= 0).any():
                    err.append(
                        float(abs(x[e[e >= 0], :2] - a["s" + t][e >= 0, 0, :2]).max())
                    )
            if t in schedule:
                idx = schedule[t]["ends"] - r["lo"]
                scores = real.get_scores(r, MODELS[:2]).astype("f")[idx]
                assert np.array_equal(x[idx, 2:], scores)
                rows[t] = dict(zip(MODELS, quantile(scores)))
        cuts[k] = dict(source=source, target=rows)
    print("native vs W bank", max(err), flush=True)
    assert max(err) < 2e-5
    np.savez(D / "weak.npz", **weak)
    for s in schedule.values():
        del s["ends"]
    p.write(
        D / "cuts.json",
        dict(
            cuts=cuts,
            schedule=schedule,
            seconds=time.time() - start,
            raw=p.digest(old / "raw.json"),
            max_abs=max(err),
            windows=sum(len(v) for t, v in weak.items() if t != "select"),
        ),
    )


def seal():
    assert real.gate() == SEAL and not (D / "sealed.json").exists()
    assert p.read(D / "lock.json")["protocol"] == p.digest(SRC / "protocol.md")
    fixed = [
        D / x
        for x in [
            "inputs.npz",
            "lock.json",
            "weak.npz",
            "cuts.json",
            "register.json",
            "prepare.json",
        ]
    ]
    for k in p.SEEDS:
        fixed.extend([D / f"pred{k}.npz", D / f"forward{k}.json"])
    p.write(
        D / "sealed.json",
        dict(
            time=time.time(),
            parent=SEAL,
            files=files(fixed),
            code=files(SRC.glob("*.py")),
        ),
    )


if __name__ == "__main__":
    import sys

    {"bank": bank, "seal": seal}[sys.argv[1]]()
