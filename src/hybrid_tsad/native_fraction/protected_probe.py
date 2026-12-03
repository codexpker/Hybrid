"""Direct probability, information and response checks for the deployed repaired law."""

import math
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .protected_eval import parent
from .trajectory_gap import OUT, self_mean
from .joint_trajectory import SEEDS, likelihoods, LOG2PI, sender, shift4
from .anchored_probe import records
from .operating_probe import regime
from .train import write


def normal_log(loc, cov, y):
    return torch.distributions.MultivariateNormal(loc, covariance_matrix=cov).log_prob(
        y
    )


def exact(m, x, rc):
    loc, blocks, a, lp = m.dense(x)
    loc, blocks, a, lp = [v.double() for v in (loc, blocks, a, lp)]
    b, c, k = blocks.shape[:3]
    y = x[:, 64:].mT.reshape(b, -1).double()
    grid = torch.arange(c * 8, device=x.device).expand(b, -1)
    j = grid[grid // 8 != rc[:, None]].reshape(b, -1)
    i = grid[grid // 8 == rc[:, None]].reshape(b, 8)
    bi = torch.arange(b, device=x.device)[:, None, None, None]
    ki = torch.arange(k, device=x.device)[None, :, None, None]
    result = []
    rest = []
    for source in range(-1, c):
        cov = blocks.clone()
        if source >= 0:
            cov[:, source] *= 2
        d = (
            cov.permute(0, 2, 1, 3, 4).unsqueeze(-2)
            * torch.eye(c, device=x.device)[None, None, :, None, :, None]
        ).reshape(b, k, 8 * c, 8 * c)
        cv = a[:, None] @ d @ a[:, None].mT
        sub = lambda i, j: cv[bi, ki, i[:, None, :, None], j[:, None, None, :]]
        peer = normal_log(loc.gather(1, j)[:, None], sub(j, j), y.gather(1, j)[:, None])
        result.append((lp + normal_log(loc[:, None], cv, y[:, None])).logsumexp(-1))
        rest.append((lp + peer).logsumexp(-1))
        if source == -1:
            gain = torch.linalg.solve(sub(j, j), sub(j, i)).mT
            means = loc.gather(1, i)[:, None] + (
                gain @ (y - loc).gather(1, j)[:, None, :, None]
            ).squeeze(-1)
            cc = sub(i, i) - gain @ sub(j, i)
            post = (lp + peer).softmax(-1)
            mean = (post[..., None] * means).sum(1)
            diff = means - mean[:, None]
            var = (
                (cc + diff[..., None] * diff[..., None, :]) * post[..., None, None]
            ).sum(1)
    n = result[0]
    q = torch.stack(result[1:]).logsumexp(0) - math.log(c)
    local_n = -(n - rest[0]) / 8
    local_b = -(q - (torch.stack(rest[1:]).logsumexp(0) - math.log(c))) / 8
    return mean, var, local_n, local_b, n, q


def checks():
    log = []
    for seed in SEEDS:
        m, _ = parent("protected", seed, "source")
        x, ids = records(680001, 8, 4, 0.04, "clean")
        rc = ids[:, 4]
        ix = torch.arange(len(x), device=x.device)
        with torch.no_grad():
            h = x[:, :64].mT
            b, center, _, edge, g, p, ld, desc = m.structure(x)
            xb = torch.cat([h, b], -1).mT
            gold = m.old.parts(xb)
            torch.testing.assert_close(center, gold[0], atol=1e-5, rtol=1e-5)
            mean, var, _, _, normal, background = exact(m, x, rc)
            z = x.clone()
            z[ix, 64:, rc] += 3
            mm, vv, *_ = exact(m, z, rc)
            torch.testing.assert_close(mean, mm, rtol=0, atol=0)
            torch.testing.assert_close(var, vv, rtol=0, atol=0)
            f = m.features(x)
            n, q, d = likelihoods(f)
            err = max(
                float((n - normal).abs().max()), float((background - q).abs().max())
            )
            assert err < 0.003, err
            # b is the same protected prediction even when its own history moves.
            z = x.clone()
            z[ix, :64, rc] += 1
            db = (self_mean(m.old, z[:, :64].mT)[ix, rc] - b[ix, rc]).abs().max()
            assert db < 1e-4
            y = x[:, 64:].mT
            tx = g[..., None] * shift4(sender(y - b, edge))
            logs, lp = m.noise(desc)
        w = (
            torch.linspace(-0.06, 0.06, 10, device=x.device)
            .reshape(2, 5)
            .requires_grad_()
        )
        r = (
            (y - center - tx).unsqueeze(2)
            - w[:, 0, None]
            - w[:, 1, None] * center.mean(-1, True).unsqueeze(2)
            - w[:, 2, None] * (center - center.mean(-1, True)).unsqueeze(2)
            - w[:, 3, None] * tx.unsqueeze(2)
        )
        energy = torch.einsum("bcki,bcij,bckj->bck", r, p, r) * logs.exp()
        ln = (
            (lp + w[:, 4]).log_softmax(-1)
            - 0.5 * (energy - ld[..., None] - 8 * logs + 8 * LOG2PI).sum(1)
        ).logsumexp(-1)
        fast = likelihoods(f, w)[0]
        grad = (
            (
                torch.autograd.grad(ln.mean(), w)[0]
                - torch.autograd.grad(fast.mean(), w)[0]
            )
            .abs()
            .max()
            .item()
        )
        assert grad < 0.01 and torch.allclose(ln, fast, atol=0.003, rtol=0.0001)
        log.append(
            dict(
                seed=seed,
                dense_normal_and_background_error=err,
                gradient_error=grad,
                anchor_shift_max=float(db),
                completion_error=float((center - gold[0]).abs().max()),
                hidden_mean_or_cov_error=0,
            )
        )
    write(OUT / "checks.json", log)


@torch.no_grad()
def probe():
    rows = []
    for seed in SEEDS:
        m, _ = parent("protected", seed, "source")
        for bank, start, ps in [
            ("archived", 680001, 721031),
            ("new_draw", 848021, 948031),
        ]:
            plat, prc = regime(ps, 96)
            for lag, noise, end, state in [
                (l, n, 191, False) for l in (4, 8, 16) for n in (0.04, 0.4)
            ] + [(8, 0.1, t, True) for t in (120, 191)]:
                vals = {}
                for view in (
                    ("clean", "propagated", "violation")
                    if state
                    else ("clean", "propagated", "delay", "weak")
                ):
                    if state:
                        x, rc = plat[view][:, end - 71 : end + 1], prc
                    else:
                        x, ids = records(start, 96, lag, noise, view)
                        rc = ids[:, 4]
                    mean, var, n, b, full, back = exact(m, x, rc)
                    vals[view] = [
                        a.cpu().numpy()
                        for a in (n, b, n - b, (back - full) / (8 * x.shape[-1]))
                    ]
                for pos, neg in (
                    [
                        ("violation", "propagated"),
                        ("violation", "clean"),
                        ("propagated", "clean"),
                    ]
                    if state
                    else [
                        ("delay", "propagated"),
                        ("delay", "clean"),
                        ("weak", "clean"),
                        ("propagated", "clean"),
                    ]
                ):
                    for name, a, b in zip(
                        ("local_N", "local_B", "local", "system"), vals[pos], vals[neg]
                    ):
                        rows.append(
                            dict(
                                seed=seed,
                                bank=bank,
                                family="platform" if state else "response",
                                lag=lag,
                                noise=noise,
                                end=end,
                                contrast=pos + "-" + neg,
                                unit=name,
                                auc=roc_auc_score(
                                    np.r_[np.ones(96), np.zeros(96)], np.r_[a, b]
                                ),
                                paired_difference=np.mean(a - b),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "probe.csv", index=False)


if __name__ == "__main__":
    (checks if sys.argv[1] == "check" else probe)()
