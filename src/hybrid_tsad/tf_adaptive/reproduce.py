"""Run from a separately extracted source tree in a clean process after the seal."""

import time
import numpy as np
import torch
from ..tf_five.numeric import numeric
from ..tf_five.score import chunk
from ..tf_five.adapt import state_id
from ..tf_five.model import new_head
from .banks import timing, weak
from .model import Endpoint, parent, Gate, load
from .plan import ROOT, OUT, SRC, STATES, SEEDS, read, write, digest
from .real import gate, axis, compile_kernel, volume, counts, subset_metrics


def test_ranges():
    compile_kernel()
    rng = np.random.default_rng(1220)
    y = np.zeros(4097, dtype=int)
    y[
        [0, 4, 7, 8, 11, 12, 13, 16, 22, 58, 1023, 1025, 1029, 1038, 3071, 3073, 4096]
    ] = 1
    s = rng.normal(size=len(y)).round(1)
    w = counts(5, 91219101)[:8]
    from .real import order

    result = volume(y, s, w)
    for row, o in zip(result, order(w)):
        j = np.concatenate(
            [np.arange(i * 1024, min(i * 1024 + 1024, len(y))) for i in o]
        )
        ref = subset_metrics(np.arange(len(j)), s[j], y[j], 0, len(j))
        np.testing.assert_allclose(
            row, [ref["VUS_PR"], ref["VUS_ROC"]], atol=1e-10, rtol=0
        )
    return len(w)


@torch.no_grad()
def check(k):
    samples = {}
    for name in [
        "PSM",
        "SWAT",
        "machine-2-1",
        "machine-3-4",
        next(n for n in axis(k, "public") if n.startswith("sk_")),
    ]:
        p = ROOT / axis(k, "public")[name]["parts"][0][0]
        m = read(p / "done.json")
        j = m["job"]
        get = numeric(name, j["origin"], j["stamp"], j["file"])
        bs = 2048 // m["channels"]
        n = min(bs, m["n"])
        x = chunk(get(np.arange(j["a"], j["a"] + n)), bs)
        samples[name] = (x, np.load(p / "scores.npy")[:n], m["names"])
    d = ROOT / f"scores/{k}/controlled"
    cols = read(d / "done.json")["names"]
    with np.load(d / "bank.npz") as bank:
        samples["lag"] = (
            torch.from_numpy(timing("fresh", 3, 2)[0][3]).cuda(),
            bank["t_fresh_3_2"][3],
            cols,
        )
        samples["weak"] = (
            torch.from_numpy(weak("fresh", 4)[0][1, :128]).cuda(),
            bank["fresh_4"][1, :128],
            cols,
        )
    clone = parent(k)
    weights = load(k, "Global", Gate(k, "Global"))
    q = (weights.u.softmax(0) * 4).tolist()
    init = state_id(new_head(k))
    assert init == read(ROOT / f"jobs/{k}/Adaptive.11/done.json")["initial"]
    meta = dict(
        pool=clone.w.tolist(),
        gamma=float(clone.gamma),
        bias=float(clone.m.tf.bias),
        global_weights=q,
        adaptive_normal=read(ROOT / f"jobs/{k}/Adaptive/done.json")["mean"],
        initial=init,
        stats=digest(ROOT / f"cache/{k}/H0/done.json"),
    )
    checks = []
    for name in STATES:
        e = Endpoint(k, name)
        off = name.split(".")[0] + ".off"
        for task, (x, y, names) in samples.items():
            z = e(x)
            raw = e(x, off=True) if task == "lag" else None
            diff = float(abs(z[: len(y)].cpu().numpy() - y[:, names.index(name)]).max())
            assert diff < 2e-4, (task, name, diff)
            if raw is not None:
                assert np.array_equal(raw.cpu().numpy(), y[:, names.index(off)])
            checks.append(dict(task=task, model=name, n=len(y), error=diff))
        x = samples["lag"][0]
        empty = torch.zeros_like(x, dtype=torch.bool)
        assert torch.equal(e(x, empty), clone(x, empty))
        assert e(x, empty).isfinite().all()
    return dict(meta=meta, checks=checks)


def run():
    t = time.time()
    stamp = gate()
    result = {k: check(k) for k in SEEDS}
    write(
        OUT / "independent.json",
        dict(
            seal=stamp,
            code={p.name: digest(p) for p in SRC.glob("*.py")},
            states=result,
            start=t,
            seconds=time.time() - t,
        ),
    )


if __name__ == "__main__":
    run()
