"""Conditional response of the fitted repair under the same receiver-history intervention."""

import pandas as pd
import torch
from .protected_eval import OUT, parent
from .anchored_cross import normals
from .anchored_probe import records
from .joint_trajectory import SEEDS, LOG2PI, score, shift4, sender


def prediction(m, x, rc):
    index = torch.arange(len(x), device=x.device)
    z = x.clone()
    z[index, 64:, rc] = 0
    b, center, _, edge, g, p, ld, desc = m.structure(z)
    logs, lp = m.noise(desc)
    p = p.double()
    g = g.double()
    y = z[:, 64:].mT.double()
    e = y - center - g[..., None] * shift4(sender(y - b, edge))
    eye = torch.eye(8, device=x.device, dtype=e.dtype)
    own = torch.arange(y.shape[1], device=x.device)[None, :] == rc[:, None]
    j = (
        own[..., None, None] * eye
        - (g * (edge == rc[:, None]))[..., None, None] * shift4(eye).mT
    )
    t = logs.double().exp()
    info = torch.einsum("bcji,bcjh,bck,bchl->bkil", j, p, t, j)
    grad = torch.einsum("bcji,bcjh,bck,bch->bki", j, p, t, e)
    cov = torch.linalg.inv(info)
    means = -(cov @ grad[..., None]).squeeze(-1)
    energy = (e[..., None, :] @ p @ e[..., None])[..., 0, 0]
    ln = lp - 0.5 * (energy[..., None] * t - ld[..., None] - 8 * logs + 8 * LOG2PI).sum(
        1
    )
    at_zero = -0.5 * (
        (means[..., None, :] @ info @ means[..., None])[..., 0, 0]
        - torch.linalg.slogdet(info).logabsdet
        + 8 * LOG2PI
    )
    wt = (ln - at_zero).softmax(-1)
    mean = (wt[..., None] * means).sum(1)
    diff = means - mean[:, None]
    return mean, (
        (cov + diff[..., None] * diff[..., None, :]) * wt[..., None, None]
    ).sum(1)


@torch.no_grad()
def run():
    from .protected_probe import exact

    hs = []
    rows = []
    for seed in SEEDS:
        m, _ = parent("protected", seed, "source")
        xx, ids = records(680001, 4, 4, 0.04, "clean")
        a, b = prediction(m, xx, ids[:, 4])
        aa, bb, *_ = exact(m, xx, ids[:, 4])
        torch.testing.assert_close(a, aa, atol=2e-5, rtol=5e-5)
        torch.testing.assert_close(b, bb, atol=2e-5, rtol=5e-5)
        for name, x in normals():
            if name.startswith("source") and not name.endswith("-0"):
                continue
            x = x[:4].contiguous()
            i = torch.arange(len(x), device=x.device)
            rc = (i * 3 + 1) % x.shape[-1]
            mean, var = prediction(m, x, rc)
            s = score(m.features(x))
            z = x.clone()
            z[i, :64, rc] += 1
            mm, vv = prediction(m, z, rc)
            ss = score(m.features(z))
            for j in range(len(x)):
                hs.append(
                    dict(
                        seed=seed,
                        record=name,
                        receiver=int(rc[j]),
                        window=j,
                        delta_mean=float((mm - mean)[j].mean()),
                        relative_precision_change=float(
                            (vv[j].inverse() - var[j].inverse()).norm()
                            / var[j].inverse().norm()
                        ),
                        score_before=float(s[j]),
                        score_after=float(ss[j]),
                    )
                )
        for bank, start in (("archived", 680001), ("new_draw", 848021)):
            for lag in (4, 8, 16):
                for noise in (0.04, 0.4):
                    for view in ("clean", "propagated", "delay", "weak"):
                        x, ids = records(start, 96, lag, noise, view)
                        rc = ids[:, 4]
                        i = torch.arange(96, device=x.device)
                        mean, var = prediction(m, x, rc)
                        z = x.clone()
                        z[i, 64 - lag : 72 - lag, ids[:, 0]] += 0.01
                        mp = prediction(m, z, rc)[0]
                        rows.append(
                            dict(
                                seed=seed,
                                bank=bank,
                                lag=lag,
                                noise=noise,
                                view=view,
                                RMSE=float(
                                    (mean - x[i, 64:, rc]).square().mean().sqrt()
                                ),
                                effective_gain=float((mp - mean).mean() / 0.01),
                                variance=float(var.diagonal(dim1=-1, dim2=-2).mean()),
                            )
                        )
    pd.DataFrame(hs).to_csv(OUT / "protected_shift.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "protected_chain.csv", index=False)


if __name__ == "__main__":
    run()
