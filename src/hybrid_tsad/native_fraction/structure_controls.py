"""Same-record frozen-mean/precision interventions and label-free normal tail controls."""

import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .structure_chain import OUT, readouts, ideal_law, frozen_law, records, SEEDS
from .structured_innovation import pack, evaluate
from .structured_fit import fitted
from .peer_state_run import parent, source_flat, windows, normal_data
from .train import batches, normal_groups


@torch.no_grad()
def cross():
    rows = []
    for seed in SEEDS:
        net, _ = parent("protected", seed, "source")
        flat = source_flat("peer", seed, "source")
        for bank, start in (("archived", 680001), ("resampled", 848021)):
            for lag in (4, 8, 16):
                for noise in (0.04, 0.4):
                    vals = {}
                    for view in ("clean", "weak", "propagated", "delay"):
                        x, ids = records(start, 96, lag, noise, view)
                        normal = ideal_law(x)
                        learned = frozen_law(net, flat, x)
                        for tag, m, p in (
                            (
                                "generating propagation + network precision",
                                normal,
                                learned,
                            ),
                            (
                                "network propagation + generating precision",
                                learned,
                                normal,
                            ),
                        ):
                            o = readouts((m[0], p[1], p[2], *m[3:]))
                            for key in (
                                "local_direction",
                                "local_nll",
                                "system_nll",
                                "system_direction",
                            ):
                                a = o[key]
                                if a.ndim == 2:
                                    a = a[
                                        torch.arange(len(x), device=x.device), ids[:, 4]
                                    ]
                                vals[tag, key, view] = a.cpu().numpy()
                    for pos, neg in (("weak", "clean"), ("delay", "propagated")):
                        for (tag, key, v), a in vals.items():
                            if v == pos:
                                b = vals[tag, key, neg]
                                rows.append(
                                    dict(
                                        bank=bank,
                                        seed=seed,
                                        lag=lag,
                                        noise=noise,
                                        law=tag,
                                        stat=key,
                                        contrast=pos,
                                        auc=roc_auc_score(
                                            np.r_[np.ones(len(a)), np.zeros(len(b))],
                                            np.r_[a, b],
                                        ),
                                    )
                                )
    pd.DataFrame(rows).to_csv(OUT / "cross.csv", index=False)


@torch.no_grad()
def controls():
    rows = []
    tests = []
    for seed in SEEDS:
        m, _ = parent("protected", seed, "source")
        flat = source_flat("peer", seed, "source")
        w = fitted("adaptive", seed)
        xs = list(
            zip(
                ("TEP", "HAI"),
                batches(
                    normal_groups("source")["select"], np.random.default_rng(79355), 128
                ),
            )
        )
        for task in ("PSM", "SWAT"):
            _, v = normal_data(task)
            v = torch.tensor(v, dtype=torch.float32, device="cuda")
            ends = np.arange(71, len(v), 72)
            ends = ends[np.linspace(0, len(ends) - 1, min(len(ends), 1024), dtype=int)]
            xs.extend(
                (task, windows(v, e))
                for e in np.array_split(ends, (len(ends) + 127) // 128)
            )
        by = {}
        for domain, x in xs:
            f, raw = pack(m, flat, x, details=True)
            nll, loc, s, alpha, q, _ = evaluate(f, w, "adaptive", "details")
            by.setdefault(domain, []).append(
                torch.stack(
                    (
                        s,
                        loc.max(1).values,
                        loc.max(1).values / loc.sum(1),
                        nll,
                        raw[3].float().mean(1),
                        (loc[:, 3] if domain == "SWAT" else torch.zeros_like(s)),
                    ),
                    1,
                )
                .cpu()
                .numpy()
            )
        for domain, rows_ in by.items():
            a = np.concatenate(rows_)
            for k, j in enumerate(
                (
                    "system_score",
                    "max_local",
                    "max_fraction",
                    "joint_nll",
                    "active_edge_fraction",
                    "AIT201_local",
                )
            ):
                if k == 5 and domain != "SWAT":
                    continue
                rows.append(
                    dict(
                        seed=seed,
                        domain=domain,
                        measure=j,
                        n=len(a),
                        median=np.median(a[:, k]),
                        p95=np.quantile(a[:, k], 0.95),
                        p99=np.quantile(a[:, k], 0.99),
                    )
                )
        x, ids = records(680001, 12, 4, 0.04, "clean")
        rc = ids[:, 4]
        i = torch.arange(len(x), device=x.device)
        xx = x.clone()
        xx[i, 64:, rc] += 2
        f, raw = pack(m, flat, x, details=True)
        ff, other = pack(m, flat, xx, details=True)
        # Own block intervention leaves every strictly historical selector and metric unchanged.
        for j in (0, 1, 2, 3, 5):
            torch.testing.assert_close(raw[j], other[j], rtol=0, atol=0)
        from .structured_innovation import WIDTHS

        for j in (0, 2, 4, 5, 6, 7, 8):
            torch.testing.assert_close(
                f.split(WIDTHS, -1)[j], ff.split(WIDTHS, -1)[j], rtol=0, atol=0
            )
        # Own structural mean at its receiver does not read its masked current block.
        delta = (xx[:, 64:].mT - other[4]) - (x[:, 64:].mT - raw[4])
        err = delta[i, rc].abs().max().item()
        assert err < 3e-5
        # Rank-one Gaussian determinant lemma against direct multivariate Gaussian on one physical direction.
        e = torch.randn(
            8, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)
        )
        P = torch.diag(torch.linspace(0.4, 2, 8, dtype=e.dtype))
        d = torch.ones_like(e)
        den = d @ P @ d
        cov = P.inverse()
        dist = torch.distributions.MultivariateNormal
        r = dist(e * 0, covariance_matrix=cov + d[:, None] * d / den).log_prob(
            e
        ) - dist(e * 0, covariance_matrix=cov).log_prob(e)
        err2 = float(abs(r - ((e @ P @ d) ** 2 / den / 4 - np.log(2) / 2)))
        assert err2 < 1e-8
        tests.append(dict(seed=seed, mean_isolation=err, rank_one_logratio_error=err2))
    pd.DataFrame(rows).to_csv(OUT / "normal_tail.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "checks.csv", index=False)


if __name__ == "__main__":
    (cross if sys.argv[1] == "cross" else controls)()
