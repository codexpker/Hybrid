"""Check the selected source models against direct holdout and bypass counterfactuals."""

import numpy as np
import pandas as pd
import torch
from .operating_state import RESPONSE_OUT, SEEDS, parent
from .operating_adapt import extract, score
from .anchored_probe import records
from .revision_tail import groups
from .train import batches


def run():
    rows = []
    for seed in SEEDS:
        model, sha = parent("response_adaptive", seed)
        normal = next(
            batches(groups("source")["select"], np.random.default_rng(88201), 16)
        )
        lag, ids = records(680001, 96, 4, 0.04, "propagated")
        for data, x, rc in [
            (
                "source_select",
                normal,
                torch.ones(len(normal), device=normal.device, dtype=torch.long),
            ),
            ("lag4", lag, ids[:, 4]),
        ]:
            b = torch.arange(len(x), device=x.device)
            xx = x.clone().requires_grad_()
            mu, p, order, f, c = model.distribution_block(xx)
            g = torch.autograd.grad(mu[b, rc].mean(-1).sum(), xx)[0]
            with torch.no_grad():
                changed = x.clone()
                changed[b, 64:, rc] += 100
                mu2, p2, order2, _, c2 = model.distribution_block(changed)
                own = max(
                    float((a[b, rc] - y[b, rc]).abs().max())
                    for a, y in [(mu, mu2), (p, p2), (order, order2), (c, c2)]
                )
                assert own == 0 and g[b, 64:, rc].abs().max() == 0
                shifted = x.clone()
                shifted[b, :64, rc] += 2
                f2 = model.components(shifted)[0]
                state_error = (f[0][b, rc] - f2[0][b, rc]).abs().max().item()
                origin_error = (f[2][b, rc, 0] - f2[2][b, rc, 0]).abs().max().item()
                cache, debiased = extract(model, x, with_dc=True)
                _, d, v, p, _ = model.components(x)
                response = (c[..., 1:, None] * v).sum(-2)
                r = x[:, 64:].mT - (d + c[..., :1] + response - response.mean(-1, True))
                q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0]
                bypass_err = (score(q, 1) - score(debiased, 1)).abs().max().item()
                assert state_error == 0 and origin_error < 1e-4 and bypass_err < 1e-3
                rows.append(
                    dict(
                        seed=seed,
                        data=data,
                        sha=sha,
                        hidden_error=own,
                        peer_level_gradient=g[:, 64:].abs().max().item(),
                        own_shift_state_error=state_error,
                        own_shift_origin_error=origin_error,
                        dc_bypass_score_error=bypass_err,
                    )
                )
    pd.DataFrame(rows).to_csv(RESPONSE_OUT / "isolation.csv", index=False)


if __name__ == "__main__":
    run()
