"""Independent direct density, directional odds, order gradient and future isolation checks."""

import math
import numpy as np
import pandas as pd
import torch
from .structured_fit import OUT, SEEDS, fitted, parent, source_flat
from .structured_innovation import pack, evaluate, WIDTHS
from .train import normal_groups, batches
from .joint_trajectory import LOG2PI


def main():
    rows = []
    for seed in SEEDS:
        net, _ = parent("protected", seed, "source")
        flat = source_flat("peer", seed, "source")
        w = fitted("adaptive", seed).double().requires_grad_()
        for name, x in zip(
            ("TEP", "HAI"),
            batches(
                normal_groups("source")["select"], np.random.default_rng(79355), 32
            ),
        ):
            # Original forward is float32; verify its Gaussian and rank-one densities in double.
            f, raw = pack(net, flat, x, details=True)
            w32 = w.detach().float().requires_grad_()
            n, local_score, s, alpha, _, _ = evaluate(f, w32, "adaptive", "details")
            e, u, d, scale, lp, _ = evaluate(f, w32, "adaptive", "law")
            S = (
                torch.eye(8, device=x.device)
                + d[..., None, None] * u[..., None] * u[..., None, :]
            ).double()
            P = S[:, :, None] * scale.double()[..., None, None]
            chol = torch.linalg.cholesky(P)
            cov = torch.cholesky_inverse(chol)
            ld0 = f.split(WIDTHS, -1)[5].double()

            def logpdf(cv):
                r = e.double()[:, :, None, :, None]
                return -0.5 * (
                    (r.mT @ torch.linalg.solve(cv, r))[..., 0, 0]
                    + torch.linalg.slogdet(cv).logabsdet
                    + 8 * LOG2PI
                )

            ref = logpdf(cov)
            joint = -(lp.double() + (ref + ld0 / 2).sum(1)).logsumexp(-1) / (
                8 * f.size(1)
            )
            dirs = f.split(WIDTHS, -1)[4].double().reshape(*f.shape[:2], 2, 8)
            alternatives = []
            for i in range(2):
                axis = dirs[:, :, i, None, :, None]
                den = axis.mT @ P @ axis
                alternatives.append(logpdf(cov + axis @ axis.mT / den))
            logalt = torch.stack(alternatives, -1).logsumexp(-1) - math.log(2)
            test = (
                (
                    (lp[:, None] + logalt).logsumexp(-1)
                    - (lp[:, None] + ref).logsumexp(-1)
                )
                .sigmoid()
                .mean(1)
            )
            torch.testing.assert_close(n.double(), joint, atol=2e-4, rtol=2e-4)
            torch.testing.assert_close(s.double(), test, atol=2e-5, rtol=2e-5)
            grad = torch.autograd.grad(n.mean(), w32, retain_graph=True)[0]
            grad_s = torch.autograd.grad(s.mean(), w32)[0]
            assert grad[8:12].abs().sum() > 0 and grad_s.abs().sum() > 0
            rows.append(
                dict(
                    seed=seed,
                    source=name,
                    nll_direct_error=float((n.double() - joint).detach().abs().max()),
                    score_direct_error=float((s.double() - test).detach().abs().max()),
                    order_min=float(alpha.min().detach()),
                    order_max=float(alpha.max().detach()),
                    order_nll_grad_norm=grad[8:12].norm().item(),
                    deployed_grad_norm=grad_s.norm().item(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "direct_density.csv", index=False)


if __name__ == "__main__":
    main()
