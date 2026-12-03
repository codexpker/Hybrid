"""Known-relation and normal-coverage checks using the joint model's own conditional law."""

import math
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .joint_trajectory import (
    OUT,
    SEEDS,
    K,
    LOG2PI,
    conditional,
    cov_blocks,
    dense,
    marginal_product,
    likelihoods,
    score,
    sender,
    shift4,
)
from .joint_eval import parent
from .operating_probe import regime
from .anchored_probe import records
from .revision_tail import groups
from .train import batches, write


def local_read(m, x, rc):
    law = m.law(x[:, :64].transpose(1, 2))
    mean, cov, lw = conditional(x, law, rc)
    y = x[torch.arange(len(x), device=x.device), 64:, rc]
    normal = torch.distributions.MultivariateNormal(mean, cov)
    ln = torch.logsumexp(lw + normal.log_prob(y[:, None]), -1)
    lq = (
        -2 * torch.log1p(y.square() / 27) + math.log(2 / (3 * math.pi * math.sqrt(3)))
    ).sum(-1)
    standardized = (y[:, None] - mean) / cov.diagonal(dim1=-1, dim2=-2).sqrt()
    pit = (lw.exp()[..., None] * torch.special.ndtr(standardized)).sum(1)
    return (lq - ln) / 8, score(m.features(x, law)), pit


def numeric(m, example):
    check = {}
    model = m.double()
    x = example[:6, :, :6].double()
    with torch.no_grad():
        law = model.law(x[:, :64].transpose(1, 2))
        f = model.features(x, law)
    mu, ix, g, d, v, ld, lp = law
    w = (
        torch.linspace(-0.07, 0.08, K * 5, device=x.device, dtype=x.dtype)
        .reshape(K, 5)
        .requires_grad_()
    )
    y = x[:, 64:].transpose(1, 2).unsqueeze(2)
    trans = g[..., None] * shift4(sender(y - mu, ix))
    residual = (
        y
        - mu
        - (1 + w[:, 3, None]) * trans
        - w[:, 0, None]
        - w[:, 1, None] * mu.mean(-1, keepdim=True)
        - w[:, 2, None] * (mu - mu.mean(-1, keepdim=True))
    )
    logpdf = -0.5 * (model.inner(residual, residual, d, v) - ld + 8 * LOG2PI).sum(1)
    direct = torch.logsumexp((lp + w[:, 4]).log_softmax(-1) + logpdf, -1)
    cached = likelihoods(f, w)[0]
    ga = torch.autograd.grad(direct.sum(), w)[0]
    gb = torch.autograd.grad(cached.sum(), w)[0]
    torch.testing.assert_close(ga, gb, rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(direct, cached, rtol=1e-8, atol=1e-8)
    check["adaptation_cache_value_error"] = float(
        (direct - cached).abs().max().detach()
    )
    means, covariance, logpi = dense(law)
    terms = []
    for c in range(x.shape[-1]):
        block = slice(8 * c, 8 * c + 8)
        density = torch.distributions.MultivariateNormal(
            means[..., block], covariance[..., block, block]
        )
        terms.append(
            torch.logsumexp(logpi + density.log_prob(x[:, None, 64:, c]), dim=-1)
        )
    ref = sum(terms)
    matched = marginal_product(x, law)
    torch.testing.assert_close(ref, matched, atol=1e-7, rtol=1e-8)
    check["same_weight_marginal_error"] = float((ref - matched).abs().max())
    check["adaptation_cache_gradient_error"] = float((ga - gb).abs().max())
    # Same physical model with a known slope 0.8, unit driver noise and receiver sd 0.1.
    h = torch.zeros(1, 64, 2, dtype=torch.float64, device=x.device)
    y = torch.zeros(1, 8, 2, dtype=h.dtype, device=h.device)
    mu = torch.zeros(1, 2, K, 8, dtype=h.dtype, device=h.device)
    ix = torch.tensor([[1, 0]], device=h.device)
    gain = torch.zeros_like(mu[..., 0])
    gain[:, 1] = 0.8
    diag = torch.ones_like(mu)
    diag[:, 1] = 100
    l = (
        mu,
        ix,
        gain,
        diag,
        torch.zeros_like(mu),
        diag.log().sum(-1),
        torch.full_like(gain[:, 0], -math.log(K)),
    )
    vals = {}
    for a in (0.0, 2.0, 10.0):
        for sign in (1, -1):
            y[:, :4, 0] = a
            y[:, 4:, 1] = sign * 0.8 * a
            z = torch.cat([h, y], 1)
            vals[a, sign] = float(-likelihoods(model.features(z, l))[0])
    check["legal_excess_nll_a2_a10"] = [vals[a, 1] - vals[0, 1] for a in (2.0, 10.0)]
    check["violation_excess_over_legal_a2_a10"] = [
        vals[a, -1] - vals[a, 1] for a in (2.0, 10.0)
    ]
    np.testing.assert_allclose(check["legal_excess_nll_a2_a10"], [8, 200], rtol=1e-10)
    np.testing.assert_allclose(
        check["violation_excess_over_legal_a2_a10"], [2048, 51200], rtol=1e-10
    )
    model.float()
    return check


def main():
    tic = time.monotonic()
    rows = []
    checks = []
    normal = []
    for seed in SEEDS:
        m, _ = parent("full", seed, "source")
        sample = list(
            batches(groups("source")["select"], np.random.default_rng(809361), 32)
        )
        checks.append({"seed": seed, **numeric(m, sample[0])})
        with torch.no_grad():
            for role, x in zip(("TEP", "HAI"), sample):
                history_law = m.law(x[:, :64].transpose(1, 2))
                eigen = torch.linalg.eigvalsh(cov_blocks(history_law).double())
                loc = []
                pit = []
                occ = []
                # Stratify held receivers by windows; coverage is coordinate-level, not a system alarm rate.
                for i in range(0, len(x), 4):
                    w = x[i : i + 4]
                    rc = (torch.arange(i, i + len(w), device=x.device) * 7) % w.shape[
                        -1
                    ]
                    l, sys, p = local_read(m, w, rc)
                    loc.extend(l.tolist())
                    pit.extend(p.flatten().tolist())
                    total = m.features(w)
                    occ.extend(
                        (total[..., 0] + total[..., 1]).softmax(-1)[:, 0].tolist()
                    )
                normal.append(
                    dict(
                        seed=seed,
                        role=role,
                        n=len(pit),
                        coverage90=np.mean(
                            (np.array(pit) >= 0.05) & (np.array(pit) <= 0.95)
                        ),
                        lower_tail=np.mean(np.array(pit) < 0.05),
                        upper_tail=np.mean(np.array(pit) > 0.95),
                        mean_mode0_posterior=np.mean(occ),
                        innovation_covariance_min_eigen=float(eigen.min()),
                        innovation_covariance_p50_eigen=float(eigen.median()),
                        innovation_covariance_max_eigen=float(eigen.max()),
                        local_p95=np.quantile(loc, 0.95),
                    )
                )
            for bank, first, offset in (
                ("archived", 680001, 721031),
                ("new_draw", 848021, 948031),
            ):
                platforms, receiver = regime(offset, 96)
                configs = [
                    (lag, n, 191, False) for lag in (4, 8, 16) for n in (0.04, 0.4)
                ] + [(8, 0.1, i, True) for i in (120, 191)]
                for lag, noise, end, platform in configs:
                    out = {}
                    for view in (
                        ("clean", "propagated", "violation")
                        if platform
                        else ("clean", "propagated", "delay", "weak")
                    ):
                        if platform:
                            w = platforms[view][:, end - 71 : end + 1]
                            rc = receiver
                        else:
                            w, ids = records(first, 96, lag, noise, view)
                            rc = ids[:, 4]
                        obs = local_read(m, w, rc)[:2]
                        out[view] = [a.cpu().numpy() for a in obs]
                    for pos, neg in (
                        [
                            ("violation", "propagated"),
                            ("violation", "clean"),
                            ("propagated", "clean"),
                        ]
                        if platform
                        else [
                            ("delay", "propagated"),
                            ("delay", "clean"),
                            ("weak", "clean"),
                            ("propagated", "clean"),
                        ]
                    ):
                        for j, unit in enumerate(("local", "system")):
                            a, b = out[pos][j], out[neg][j]
                            rows.append(
                                dict(
                                    seed=seed,
                                    bank=bank,
                                    family="platform" if platform else "response",
                                    lag=lag,
                                    noise=noise,
                                    end=end,
                                    unit=unit,
                                    contrast=pos + "-" + neg,
                                    n=len(a),
                                    auc=roc_auc_score(
                                        np.r_[np.ones(len(a)), np.zeros(len(b))],
                                        np.r_[a, b],
                                    ),
                                    paired_difference=np.mean(a - b),
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "probe.csv", index=False)
    pd.DataFrame(normal).to_csv(OUT / "normal.csv", index=False)
    write(
        OUT / "probability_checks.json",
        dict(checks=checks, seconds=time.monotonic() - tic),
    )


if __name__ == "__main__":
    main()
