"""Full-batch FP64 affine logits. No SELECT or QUERY in objective."""

import time
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from ..tf_pool.common import folder as old, write
from ..conditional_response.campaign import wait
from .common import ROOT, CFG, DOM, ARMS, N, locked, folder, digest, read, score
from .cache import pieces


def common(b):
    a = b["raw"][:, :3].astype(float)
    y = b["label"]
    assert set(np.unique(y)) == {0, 1}
    rows = [a * (1 - 2 * y[:, None])]
    weights = [np.full(len(a), 0.5 / len(a))]
    pos, d, s = b["pairs"].T
    clean = b["clean"][:, :3].astype(float)
    for j in range(3):
        for sign in [-1, 1]:
            ix = (d == j) & (s == sign)
            assert ix.sum() == (100 if j == 2 else 200)
            v = (clean[ix, None, :] - a[pos[ix]][None, :, :]).reshape(-1, 3)
            rows.append(v)
            weights.append(np.full(len(v), 0.5 / 6 / len(v)))
    return np.concatenate(rows), np.concatenate(weights)


def auxiliary(d, p, bank):
    ix = np.flatnonzero(p["valid"])
    base, edit = bank
    peer = p[d + "peer"][ix]
    pair = peer >= 0
    unit = p[d + "domain"][ix]
    group = unit * 8 + p["group"][ix]
    count = np.bincount(group)
    assert count.min() > 0
    w = 1 / (len(count) * count[group])
    return np.concatenate(
        [base[ix] - edit[ix], base[peer[pair]] - edit[ix[pair]]]
    ), np.r_[w * np.where(pair, 0.5, 1), w[pair] * 0.5]


def term(args, r):
    if args is None:
        return 0.0, np.zeros(2)
    x, w = args
    a = score(x, r)
    return float(w @ np.logaddexp(0, a)), x[:, 1:].T @ (w * expit(a))


def solve(fit, aux=None, factor=1):
    def loss(r, report=False):
        a, g = term(fit, r)
        b, h = term(aux, r)
        grad = g + factor * h + 2 * CFG["reg"] * (r - 1)
        val = a + factor * b + CFG["reg"] * sum((r - 1) ** 2)
        if report:
            return dict(
                total=val,
                common=a,
                extra=b,
                grad=grad.tolist(),
                common_grad=g.tolist(),
                aux_grad=h.tolist(),
            )
        return val, grad

    x = np.ones(2)
    eps = 1e-5
    delta = max(
        abs((loss(x + v)[0] - loss(x - v)[0]) / (2 * eps) - loss(x)[1][i])
        for i, v in enumerate(np.eye(2) * eps)
    )
    assert delta < 1e-8
    res = minimize(
        loss,
        x,
        jac=True,
        bounds=[tuple(CFG["bounds"])] * 2,
        method="L-BFGS-B",
        options=CFG["solver"],
    )
    r = res.x
    pg = max(abs(np.clip(r - res.jac, *CFG["bounds"]) - r))
    assert res.success and pg < 1e-6, (res, pg)
    return dict(
        r=r.tolist(),
        initial=loss(x, True),
        final=loss(r, True),
        iterations=res.nit,
        projected=float(pg),
        status=res.message,
        finite_error=float(delta),
        boundary=bool(np.isin(r, CFG["bounds"]).any()),
    )


def run(y):
    locked()
    root = folder(y)
    p = dict(np.load(ROOT / "plans.npz"))
    tasks = list(pieces(y, p))
    for k, _, _ in tasks:
        wait(root / k / "done.json")
    start = time.monotonic()
    meta = []
    arr = {d: np.full((2, N, 3), np.nan) for d in [*DOM, "extra"]}
    for k, d, idx in tasks:
        path = root / k / "bank.npz"
        m = read(path.with_name("done.json"))
        assert (
            m["sha"] == digest(path)
            and m["seed"] == y
            and m["lock"] == digest(ROOT / "lock.json")
        )
        meta.append(m)
        bank = dict(np.load(path))
        if d is None:
            b = bank
        else:
            assert np.array_equal(idx, bank["idx"])
            arr[d][:, idx] = bank["values"][:, :, :3]
    assert len(set(t["network"] for t in meta)) == 1
    heads = read(old(y) / "heads.json")
    beta = np.array(heads["weights"]["B2"][2:])
    fit = common(b)
    before = term(fit, np.ones(2))[0]
    v = heads["weak"]["B3"]["after"]
    assert abs(before - (v["general"] + v["weak"]) * 0.5) < 1e-6
    fits = {"Z": dict(r=[1.0, 1.0])}
    zero = {}
    diagnostics = []
    for k, d in zip(ARMS[1:], [None, "extra", *DOM]):
        aux = auxiliary(d, p, arr[d]) if d else None
        if aux:
            assert np.isfinite(aux[0]).all() and abs(sum(aux[1]) - 1) < 1e-10
        t = time.monotonic()
        f = solve(fit, aux)
        f["seconds"] = time.monotonic() - t
        fits[k] = f
        if d in DOM:
            test = solve(fit, aux, 0)
            zero[d] = float(max(abs(np.array(test["r"]) - fits["S"]["r"])))
            assert zero[d] < 1e-10
        print(y, k, f["r"], f["projected"])
    for k, f in fits.items():
        r = f["r"]
        f["beta"] = (beta * r).tolist()
        for flag in (False, True):
            sel = b["select"].astype(float)
            if flag:
                sel[:, 0] = sel[:, 7]
            f["off" if flag else "cut"] = float(np.quantile(score(sel, r), 0.95))
        for d, raw in arr.items():
            a = raw[:, p["valid"]]
            for j in range(8):
                mask = p["group"][p["valid"]] == j
                x = a[:, mask]
                s = score(x, r)
                change = s - x[..., 0]
                ok = s[1] > s[0]
                prior = x[1, :, 0] > x[0, :, 0]
                peer = p[d + "peer"][p["valid"]][mask]
                valid = peer >= 0
                diagnostics.append(
                    dict(
                        seed=y,
                        arm=k,
                        domain=d,
                        group=j,
                        n=len(ok),
                        fallback=int((~valid).sum()),
                        corr=np.corrcoef(x[0, :, 1:].T)[0, 1],
                        base_delta=change[0].mean(),
                        edit_delta=change[1].mean(),
                        same=ok.mean(),
                        flip=(ok != prior).mean(),
                        other=(s[1, valid] > score(raw[0, peer[valid]], r)).mean(),
                    )
                )
    assert fits["Z"]["cut"] == read(old(y) / "frozen.json")["thresholds"]["B3"]
    assert not (root / "weights.json").exists()
    write(
        root / "weights.json",
        dict(
            seed=y,
            network=meta[0]["network"],
            parent=digest(old(y) / "frozen.json"),
            lock=digest(ROOT / "lock.json"),
            original=beta.tolist(),
            gamma=heads["gamma"]["B3"],
            fits=fits,
            zero_error=zero,
            seconds=time.monotonic() - start,
            caches=meta,
            proxy=diagnostics,
        ),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
