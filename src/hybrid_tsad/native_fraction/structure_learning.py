"""Explain why normal-source likelihood learning changes the controlled response."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .structured_fit import OUT, SEEDS, fitted, source_flat, parent, records
from .structured_innovation import pack, evaluate
from .train import batches, normal_groups


@torch.no_grad()
def main():
    rows = []
    source = []
    for seed in SEEDS:
        m, _ = parent("protected", seed, "source")
        flat = source_flat("peer", seed, "source")
        w = fitted("adaptive", seed)
        weights = {
            "analytic": w * 0,
            "learned_mean": torch.cat((w[:8], w[8:] * 0)),
            "learned_precision": torch.cat((w[:8] * 0, w[8:])),
            "selected": w,
        }
        for name, x in zip(
            ("TEP", "HAI"),
            batches(
                normal_groups("source")["select"], np.random.default_rng(79355), 128
            ),
        ):
            f, raw = pack(m, flat, x, details=True)
            ix, lag, beta, use, err, sd = raw[:6]
            t = torch.arange(40, 64, device=x.device) - lag[..., None]
            train = x[:, :64].mT
            r = train[..., 40:64] - beta[..., None] * train.gather(
                1, ix[..., None].expand_as(train)
            ).gather(2, t)
            for label, mask in (("accepted", use), ("fallback", ~use)):
                if not mask.any():
                    continue
                for state, ww in weights.items():
                    e, _, _, _, _, _ = evaluate(f, ww, "adaptive", "law")
                    physical = torch.linalg.solve(
                        raw[6].double(), e.double()[..., None]
                    )[..., 0]
                    bias = (
                        r.mean(-1)[mask]
                        if label == "accepted"
                        else torch.full_like(sd[mask], torch.nan)
                    )
                    source.append(
                        dict(
                            seed=seed,
                            source=name,
                            group=label,
                            state=state,
                            n=int(mask.sum()),
                            n_total=use.numel(),
                            validation_bias_abs_median=float(bias.abs().median()),
                            validation_bias_in_sd_p95=float(
                                (bias.abs() / sd[mask]).quantile(0.95)
                            ),
                            endpoint_level_MSE=float(
                                physical[mask].mean(-1).square().mean()
                            ),
                            endpoint_shape_MSE=float(
                                physical[mask].var(-1, correction=0).mean()
                            ),
                        )
                    )
        for bank, start in (("archived", 680001), ("resampled", 848021)):
            for lag in (4, 8, 16):
                for noise in (0.04, 0.4):
                    vals = {}
                    for view in ("clean", "weak", "propagated", "delay"):
                        x, ids = records(start, 96, lag, noise, view)
                        i = torch.arange(len(x), device=x.device)
                        rc = ids[:, 4]
                        f, raw = pack(m, flat, x, details=True)
                        for state, v in weights.items():
                            n, local_score, s, _, _, _ = evaluate(
                                f, v, "adaptive", "details"
                            )
                            e, *_ = evaluate(f, v, "adaptive", "law")
                            r = torch.linalg.solve(
                                raw[6][i, rc].double(), e[i, rc].double()[..., None]
                            )[..., 0]
                            vals[state, view] = (
                                s.cpu().numpy(),
                                local_score[i, rc].cpu().numpy(),
                                r.square().mean().sqrt().item(),
                            )
                    for pos, neg in (("weak", "clean"), ("delay", "propagated")):
                        for state in weights:
                            a = vals[state, pos]
                            b = vals[state, neg]

                            def auc(i):
                                return roc_auc_score(
                                    np.r_[np.ones(len(a[i])), np.zeros(len(b[i]))],
                                    np.r_[a[i], b[i]],
                                )

                            rows.append(
                                dict(
                                    seed=seed,
                                    bank=bank,
                                    lag=lag,
                                    noise=noise,
                                    state=state,
                                    contrast=pos,
                                    local=auc(1),
                                    system=auc(0),
                                    clean_rmse=vals[state, "clean"][2],
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "learning_intervention.csv", index=False)
    pd.DataFrame(source).to_csv(OUT / "source_reference.csv", index=False)


if __name__ == "__main__":
    main()
