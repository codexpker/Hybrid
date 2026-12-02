"""Full conditional marginal oracles for every receiver in the known lag-eight generator."""

import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from ..normal_agreement_probe import simulate, PHI
from .revision import OUT, parent
from .train import W


@torch.no_grad()
def run():
    plan = json.loads((W / "results/normal_agreement_v1/plan.json").read_text())[
        "simulation"
    ]
    rows = []
    leads = torch.arange(1, 9, device="cuda")
    ar_cov = PHI ** (leads[:, None] - leads).abs() * (
        1 - PHI ** (2 * torch.minimum(leads[:, None], leads))
    )
    for variant in ("old", "full"):
        m, _ = parent(variant, 2025)
        for width, lag, seed in plan:
            if lag != 8:
                continue
            n = width // 2
            variants, _, (_, r) = simulate(width, lag, seed)
            P = torch.linalg.inv(ar_cov).expand(width, 8, 8).clone()
            P[n : 2 * n] = torch.eye(8, device="cuda") / 0.04**2
            for edit, v in variants.items():
                w = torch.tensor(
                    np.stack([v[t - 71 : t + 1] for t in range(len(v) - 32, len(v))]),
                    device="cuda",
                    dtype=torch.float,
                )
                h, y = w.transpose(1, 2).split((64, 8), -1)
                mu, s, prec, _ = m.distribution(h)
                oracle = h[:, :, -1:] * (PHI**leads)
                oracle[:, n : 2 * n] = h[:, :n, -8:]
                for mean, loc in (("learned", mu), ("analytic", oracle)):
                    for precision, p in (
                        ("learned", prec / s.square().unsqueeze(-1)),
                        ("analytic", P),
                    ):
                        e = (y - loc).unsqueeze(-1)
                        nll = (
                            (e.mT @ p @ e).flatten(2).squeeze(-1)
                            - torch.linalg.slogdet(p).logabsdet
                        ) / 16
                        local = nll.mean(0).cpu().tolist()
                        for c in range(width):
                            rows.append(
                                dict(
                                    variant=variant,
                                    width=width,
                                    record=seed,
                                    edit=edit,
                                    mean=mean,
                                    precision=precision,
                                    receiver=c,
                                    edited_follower=c == r,
                                    local=local[c],
                                    system=nll.amax(-1).mean().item(),
                                )
                            )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "all_oracle_variables.csv.gz", index=False, compression="gzip")
    out = []
    for keys, g in d[d.edited_follower].groupby(
        ["variant", "width", "mean", "precision"]
    ):
        for k in ("local", "system"):
            v = g.pivot(index="record", columns="edit", values=k)
            for pos, neg in (
                ("extra_delay", "propagated"),
                ("extra_delay", "clean"),
                ("weak", "weak_propagated"),
            ):
                a, b = v[pos], v[neg]
                out.append(
                    dict(
                        zip(("variant", "width", "mean", "precision"), keys),
                        stat=k,
                        positive=pos,
                        control=neg,
                        auc=roc_auc_score(
                            np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]
                        ),
                        signed_difference=(a - b).mean(),
                    )
                )
    pd.DataFrame(out).to_csv(OUT / "all_oracle_auc.csv", index=False)


if __name__ == "__main__":
    run()
