"""Independent finite-difference and density identities on disjoint normal source records."""

import numpy as np
import torch

from .adapt import terms
from .evaluate import load
from .train import ROOT, batches, normal_groups, write


def run():
    groups = normal_groups("source")["select"]
    panel = list(batches(groups, np.random.default_rng(48925), 24))
    results = []
    for seed in (2025, 2026, 2027):
        m, _ = load("adaptive", seed, "source", "fresh")
        for dom, x in zip(("TEP", "HAI"), panel, strict=True):
            h, y = x.transpose(1, 2).split((64, 8), -1)
            mu, s, p, a = m.distribution(h)
            r = (y - mu) / s
            v, _ = m(x)
            eig = torch.linalg.eigvalsh(p)
            dist = torch.distributions.MultivariateNormal(
                mu.double(),
                precision_matrix=p.double() / s.double().square().unsqueeze(-1),
            )
            ll = (v[..., 0] - v[..., 3]) / 16 + v[..., 4]
            err = (
                (ll.double() + dist.log_prob(y.double()) / 8 + 0.5 * np.log(2 * np.pi))
                .abs()
                .max()
                .item()
            )
            assert torch.allclose(
                ll.double() + 0.5 * np.log(2 * np.pi),
                -dist.log_prob(y.double()) / 8,
                rtol=4e-5,
                atol=2e-4,
            )
            # Derivative via the density precision alone; hold predictive mean and scale fixed.
            l = (
                (r.detach().unsqueeze(-2) @ p @ r.detach().unsqueeze(-1)).flatten()
                - torch.linalg.slogdet(p).logabsdet.flatten()
            ).mean() / 16
            # This path includes spectral-weight prediction plus the fractional basis.
            g = torch.autograd.grad(l, a)[0]
            feat = v.detach().double().cpu().numpy()
            theta = np.array([0.08, -0.02, 0.03, 0.015])
            errors = {}
            for mode in ("U", "KL", "normal_support", "rank"):
                val, analytic = terms(feat, theta, mode)

                def scalar(t):
                    return np.mean(terms(feat, t, mode)[0])

                numeric = []
                for axis in np.eye(4) * 1e-5:
                    numeric.append((scalar(theta + axis) - scalar(theta - axis)) / 2e-5)
                diff = np.max(np.abs(analytic.reshape(-1, 4).mean(0) - numeric))
                assert diff < 1e-5, (dom, mode, diff)
                errors[mode] = float(diff)
            results.append(
                dict(
                    seed=seed,
                    domain=dom,
                    order_mean=a.mean().item(),
                    order_sd=a.std().item(),
                    eigen_ratio_median=(eig[:, :, -1] / eig[:, :, 0]).median().item(),
                    mean_abs_order_grad_precision=g.abs().mean().item(),
                    max_abs_exact_nll_error=err,
                    finite_difference=errors,
                )
            )
    write(ROOT / "density_checks.json", results)


if __name__ == "__main__":
    run()
