"""Counterfactual histories of the same sealed legal and violated plateau records."""

import numpy as np
import pandas as pd
import torch
from .operating_probe import regime
from .operating_state import parent, RESPONSE_OUT, SEEDS
from .operating_adapt import score, calibration


@torch.no_grad()
def run():
    bank, rc = regime(721031, 96)
    b = torch.arange(len(rc), device=rc.device)
    rows = []
    for seed in SEEDS:
        for arm in ("adaptive", "response_adaptive", "response_rolling"):
            m, _ = parent(arm, seed)
            unit = calibration(arm, seed, "source")
            for end in (120, 191):
                legal = bank["propagated"][:, end - 71 : end + 1]
                for view in ("clean", "propagated", "violation"):
                    x = bank[view][:, end - 71 : end + 1]
                    for swap in ("observed", "legal_receiver_history_level"):
                        w = x.clone()
                        if swap != "observed":
                            w[b, :64, rc] += (legal[b, :64, rc] - x[b, :64, rc]).mean(
                                -1, True
                            )
                        f, d, v, p, _ = m.components(w)
                        coeff = m.coefficients(f)
                        peer = (coeff[..., 1:, None] * v).sum(-2)
                        mu = coeff[..., :1] + d + peer
                        err = w[:, 64:].mT - mu
                        q = (err[..., None, :] @ p @ err[..., None])[..., 0, 0]
                        h = w[:, :64].mT
                        y = h[..., 16:48]
                        a = h[..., 8:40]
                        ac = a - a.mean(-1, True)
                        # The actual strongest historical sender at lag 8, identical
                        # sender guards as the model. This is a diagnostic, not an input.
                        yc = y - y.mean(-1, True)
                        cov = yc @ ac.mT / 32
                        var = ac.square().mean(-1) + 1e-6
                        corr = (
                            cov
                            / (yc.square().mean(-1, True) + 1e-6).sqrt()
                            / var.sqrt()[:, None]
                        )
                        sid = (
                            corr.abs()
                            .masked_fill(
                                torch.eye(
                                    h.shape[1], device=h.device, dtype=torch.bool
                                ),
                                -2,
                            )
                            .argmax(-1)[b, rc]
                        )
                        slope = cov[b, rc, sid] / var[b, sid]
                        intercept = y[b, rc].mean(-1) - slope * a[b, sid].mean(-1)
                        scene = f[0] if f[0].ndim == 2 else f[0][b, rc]
                        data = dict(
                            record=np.arange(96) + 721031,
                            seed=seed,
                            end=end,
                            arm=arm,
                            view=view,
                            swap=swap,
                            lag8_sender=sid.cpu(),
                            ols_intercept=intercept.cpu(),
                            history_level=h[b, rc].mean(-1).cpu(),
                            source_or_rolling_origin=f[2][b, rc, 0].cpu(),
                            state_level=coeff[b, rc, 0].cpu(),
                            peer_dc=peer[b, rc].mean(-1).cpu(),
                            prediction=mu[b, rc].mean(-1).cpu(),
                            observation=w[b, 64:, rc].mean(-1).cpu(),
                            local=(q[b, rc] / 8).log1p().cpu() / unit,
                            system=score(q, unit).cpu(),
                        )
                        for j in range(4):
                            data["state_" + str(j)] = scene[:, j].cpu()
                        rows.append(pd.DataFrame(data))
    pd.concat(rows, ignore_index=True).to_csv(
        RESPONSE_OUT / "trajectory.csv.gz", index=False
    )


if __name__ == "__main__":
    run()
