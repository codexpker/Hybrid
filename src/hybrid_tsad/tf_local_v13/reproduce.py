"""Run from a separately extracted source tree in a clean process after the seal."""

import time

import numpy as np
import torch

from ..tf_five.numeric import numeric
from ..tf_five.score import chunk
from .banks import timing, weak
from .model import Endpoint
from .plan import OUT, ROOT, SEEDS, SRC, STATES, digest, read, write
from .real import axis, compile_kernel, counts, gate, subset_metrics, volume


def test_ranges():
    compile_kernel("check")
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
            torch.from_numpy(timing("v13", 3, 2)[0][3]).cuda(),
            bank["t_v13_3_2"][3],
            cols,
        )
        samples["weak"] = (
            torch.from_numpy(weak("v13", 4)[0][1, :128]).cuda(),
            bank["v13_4"][1, :128],
            cols,
        )
    checks = []
    for name in STATES + ["off"]:
        e = Endpoint(k, name)
        for task, (x, y, names) in samples.items():
            z = e(x)
            diff = float(abs(z.cpu().numpy()[: len(y)] - y[:, names.index(name)]).max())
            assert diff < 2e-5, (task, name, diff)
            checks.append(dict(task=task, name=name, n=len(y), error=diff))
        x = samples["lag"][0]
        mask = torch.zeros_like(x, dtype=torch.bool)
        assert (
            torch.equal(e(x, mask), e.net(x, mask)) and torch.isfinite(e(x, mask)).all()
        )
        mask[:, 0] = True
        assert torch.equal(e(x, mask), e(x.masked_fill(~mask, torch.nan)))
        own = e.net.m.own
        key = (x.shape[1], x.device)
        view = own.mask(*key)
        ref = e(x)
        own.masks[key] = view.flip(1)
        torch.testing.assert_close(ref, e(x.flip(1)), atol=1e-4, rtol=1e-4)
        own.masks[key] = view
    from ..lag_masked.data import Source
    from ..tf_multiscale.evaluate import select_data
    from .panel import Panel

    p = Panel(k)
    select = (
        torch.cat([p(x)[0] for _, z in select_data(Source()) for x in z.split(12)])
        .cpu()
        .numpy()
    )
    d = ROOT / f"scores/{k}/select"
    np.testing.assert_array_equal(select, np.load(d / "scores.npy"))
    assert np.quantile(select, 0.95, axis=0).tolist() == [
        read(d / "done.json")["cuts"][n] for n in p.keys
    ]
    return checks


def main():
    start = time.time()
    stamp = gate()
    write(
        OUT / "independent.json",
        dict(
            seal=stamp,
            dense=test_ranges(),
            checks={k: check(k) for k in SEEDS},
            code={p.name: digest(p) for p in SRC.glob("*.py")},
            start=start,
            seconds=time.time() - start,
        ),
    )


if __name__ == "__main__":
    main()
