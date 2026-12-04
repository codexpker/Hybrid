"""Full conditional diagnostics of the revised joint law and one post-seal influence check."""

import json
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr
from .structure_chain import OUT, records, readouts, ideal_law, frozen_law
from .structured_fit import SEEDS, fitted, parent, source_flat
from .structured_innovation import pack, evaluate
from .peer_state_run import ROOT, windows
from .measure import labels


@torch.no_grad()
def conditional():
    rows = []
    for seed in SEEDS:
        m, _ = parent("protected", seed, "source")
        flat = source_flat("peer", seed, "source")
        w = fitted("adaptive", seed)
        for bank, first in (("archived", 680001), ("resampled", 848021)):
            for lag in (4, 8, 16):
                for noise in (0.04, 0.4):
                    vals = {}
                    for view in ("clean", "weak", "propagated", "delay"):
                        x, ids = records(first, 96, lag, noise, view)
                        i = torch.arange(len(x), device=x.device)
                        rc = ids[:, 4]
                        f, raw = pack(m, flat, x, details=True)
                        e, u, d, scale, lp, factor = evaluate(f, w, "adaptive", "law")
                        R, ix, g, L = raw[6:]
                        P = (
                            R.mT
                            @ (
                                torch.eye(8, device=x.device)
                                + d[..., None, None] * u[..., None] * u[..., None, :]
                            )
                            @ R
                        )
                        r = torch.linalg.solve(R.double(), e.double()[..., None])[
                            ..., 0
                        ]
                        new = (
                            r,
                            P[:, :, None] * scale[..., None, None],
                            lp,
                            ix,
                            g * factor,
                            L,
                        )
                        for tag, law in (
                            ("revision", new),
                            ("generator", ideal_law(x)),
                            ("parent", frozen_law(m, flat, x)),
                        ):
                            o = readouts(law)
                            res = o["residual"][i, rc]
                            var = o["variance"][i, rc]
                            if tag == "revision":
                                torch.testing.assert_close(
                                    o["system_nll"],
                                    evaluate(f, w, "adaptive", "nll").double(),
                                    rtol=1e-4,
                                    atol=2e-5,
                                )
                            tt = torch.arange(184, 192, device=x.device)
                            delay_shape = torch.exp(
                                -((tt - 190) / 4).square()
                            ) - torch.exp(-((tt - 187) / 4).square())
                            signed = res / var.sqrt()
                            vals[tag, view] = dict(
                                local=o["local_direction"][i, rc],
                                system=o["system_direction"],
                                local_nll=o["local_nll"][i, rc],
                                signed_weak=signed.mean(1),
                                signed_delay=(signed * delay_shape).sum(1),
                                rms=res.square().mean(1).sqrt(),
                                meanvar=var.mean(1),
                                edge=(
                                    (ix[i, rc] == ids[:, 0])
                                    & (L[i, rc] == lag)
                                    & (g[i, rc] != 0)
                                ).float()
                                if tag == "revision"
                                else (
                                    (law[3][i, rc] == ids[:, 0])
                                    & (law[5][i, rc] == lag)
                                    & (law[4][i, rc] != 0)
                                ).float(),
                            )
                    for tag in ("revision", "generator", "parent"):
                        for pos, neg in (("weak", "clean"), ("delay", "propagated")):
                            for metric in (
                                "local",
                                "system",
                                "local_nll",
                                "signed_" + pos,
                            ):
                                a = vals[tag, pos][metric].cpu().numpy()
                                b = vals[tag, neg][metric].cpu().numpy()
                                rows.append(
                                    dict(
                                        seed=seed,
                                        bank=bank,
                                        lag=lag,
                                        noise=noise,
                                        law=tag,
                                        contrast=pos,
                                        stat=metric,
                                        auc=roc_auc_score(
                                            np.r_[np.ones(len(a)), np.zeros(len(b))],
                                            np.r_[a, b],
                                        ),
                                        clean_rms=vals[tag, "clean"]["rms"]
                                        .mean()
                                        .item(),
                                        clean_var=vals[tag, "clean"]["meanvar"]
                                        .mean()
                                        .item(),
                                        edge=vals[tag, "clean"]["edge"].mean().item(),
                                    )
                                )
    pd.DataFrame(rows).to_csv(OUT / "conditional_transfer.csv", index=False)


@torch.no_grad()
def swat():
    rows = []
    task = "SWAT"
    inp = ROOT / "inputs" / task
    cfg = json.loads((inp / "identity.json").read_text())
    data = torch.as_tensor(np.load(inp / "numeric.npy"), device="cuda")
    a, b = cfg["panels"]["query"]
    y = labels(task)
    truth = y[a:b]
    z = np.r_[0, np.cumsum(y.astype(int))]
    ends = np.arange(a, b)
    clean = z[ends + 1] == z[ends - 71]
    for seed in SEEDS:
        net, _ = parent("protected", seed, "source")
        flat = source_flat("peer", seed, "source")
        dest = OUT / "banks" / task / f"{seed}_source"
        states = json.loads((dest / "receipt.json").read_text())["weights"]
        for mode in ("Z", "replay"):
            w = torch.tensor(states[mode], device="cuda")
            vals = []
            for j in range(a, b, 192):
                f = pack(
                    net,
                    flat,
                    windows(data, np.arange(j, min(b, j + 192)) - cfg["origin"]),
                )
                _, local_score, s, *_ = evaluate(f, w, "adaptive", "details")
                ait = local_score[:, 3]
                drop = (local_score.sum(1) - ait) / (local_score.size(1) - 1)
                vals.append(torch.stack((s, ait, drop), 1).cpu().numpy())
            scores, ait, drop = np.concatenate(vals).T
            with np.load(dest / "scores.npz") as bank:
                np.testing.assert_allclose(
                    scores, bank[mode + "_query"], atol=3e-6, rtol=1e-5
                )
            for label, v in (
                ("full", scores),
                ("without_AIT201", drop),
                ("AIT201_only", ait),
            ):
                rows.append(
                    dict(
                        task=task,
                        seed=seed,
                        mode=mode,
                        diagnostic=label,
                        AP=average_precision_score(truth, v),
                        ROC_AUC=roc_auc_score(truth, v),
                        clean_n=int(clean.sum()),
                        clean_p99=np.quantile(v[clean], 0.99),
                        event_median=np.median(v[truth.astype(bool)]),
                        rank_correlation=spearmanr(v, scores).statistic,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "AIT201.csv", index=False)


if __name__ == "__main__":
    (conditional if sys.argv[1] == "conditional" else swat)()
