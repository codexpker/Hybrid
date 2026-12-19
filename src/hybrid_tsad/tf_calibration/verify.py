"""Numerical and deployment checks. V7 gradients are diagnostic only."""

import time
import numpy as np
import pandas as pd
import torch
from ..tf_mixed.fit import common, auxiliary, term
from ..tf_mixed.common import ROOT as V7
from ..tf_pool.common import write
from ..tf_mixed.inference import components
from ..lag_masked.data import Source
from ..tf_multiscale.evaluate import select_data
from .core import ROOT, YEARS, save, apply, tests
from .prepare import inputs
from .inference import Endpoint


def gradients(y):
    b, a, p, w = inputs(y, True)
    target = pd.read_csv(V7 / "release/coefficients.csv").set_index(["seed", "arm"])
    proxy = pd.read_csv(V7 / "release/proxy.csv").set_index(
        ["seed", "arm", "domain", "group"]
    )

    proxy = proxy.sort_index()

    def grad(v, wt):
        return term((v, wt), np.ones(2))[1]

    v, wt = common(b)
    n = len(b["raw"])
    bce, weak = grad(v[:n], wt[:n]), grad(v[n:], wt[n:])
    rows = []
    for arm, d in [
        ("S", None),
        ("S-extra", "extra"),
        ("PSM-U", "PSM"),
        ("SMD-U", "SMD"),
    ]:
        same = other = off = np.zeros(2)
        if d:
            v, wt = auxiliary(d, p, a[d])
            n = int(p["valid"].sum())
            same, other = grad(v[:n], wt[:n]), grad(v[n:], wt[n:])
            original = a[d].copy()
            original[1] = original[0]
            q, sw = auxiliary(d, p, original)
            assert np.array_equal(wt, sw) and not q[:n].any()
            off = grad(q[n:], wt[n:])
        prior = target.loc[y, arm]
        total = bce + weak + same + other
        check = {}
        for name, g in [
            ("common_grad", bce + weak),
            ("aux_grad", same + other),
            ("grad", total),
        ]:
            ref = np.array([prior["initial_" + name + str(i)] for i in range(2)])
            check[name] = float(abs(ref - g).max())
        assert max(check.values()) < 1e-12
        change = None
        if d:
            delta = (a[d][1, :, 1:] - a[d][0, :, 1:]) @ (
                np.array(w["fits"][arm]["r"]) - 1
            )
            values = [delta[(p["group"] == j) & p["valid"]].mean() for j in range(8)]
            old = proxy.loc[y, arm, d]
            np.testing.assert_allclose(
                values, old.edit_delta - old.base_delta, atol=1e-13, rtol=0
            )
            change = np.mean(values)
        for i, k in enumerate(["own", "joint"]):
            rows.append(
                dict(
                    seed=y,
                    arm=arm,
                    component=k,
                    source_BCE=bce[i],
                    source_weak=weak[i],
                    same=same[i],
                    other=other[i],
                    other_unedited=off[i],
                    other_edit_effect=other[i] - off[i],
                    total=total[i],
                    max_error=max(check.values()),
                    edit_minus_base=change,
                )
            )
    return rows


@torch.no_grad()
def check(y):
    raw = Endpoint(y)
    rows = []
    for d, x in select_data(Source()):
        x = x[:16]
        mask = x.isfinite()
        mask[0, 0, -1] = False
        mask[1, :, ::5] = False
        mask[2] = False
        inp = x.masked_fill(~mask, torch.nan)
        z = components(raw.base, inp).cpu().numpy()
        assert np.array_equal(raw(x, mask), raw.base(inp).cpu().numpy())
        for n in (1, 9):
            np.testing.assert_array_equal(
                raw(x[:n], mask[:n]), raw.base(inp[:n]).cpu().numpy()
            )
        for t in ("PSM", "machine-1-1"):
            m = Endpoint(y, t)
            a = m(x, mask)
            np.testing.assert_array_equal(a, apply(z, m.mapping))
            assert np.isfinite(a).all()
            split = np.concatenate([m(b) for b in inp.split(8)])
            single = np.concatenate([m(b) for b in inp.split(1)])
            err = float(max(abs(a - split).max(), abs(a - single).max()))
            native = np.concatenate(
                [components(raw.base, b).cpu().numpy() for b in inp.split(1)]
            )
            native_err = abs(a - apply(native, m.mapping))
            assert err < 1e-5, err
            rows.append(
                dict(
                    seed=y,
                    source=d,
                    mapping=t,
                    max_deviation=err,
                    native_max=native_err.max(),
                    native_index=native_err.argmax(),
                    native_z_max=abs(z[:, 0] - native[:, 0]).max(),
                )
            )
    return rows


if __name__ == "__main__":
    tests()
    start = time.monotonic()
    save("gradients", [row for y in YEARS for row in gradients(y)])
    save("reload", [row for y in YEARS for row in check(y)])
    write(ROOT / "verified.json", dict(seconds=time.monotonic() - start))
    print("verified")
