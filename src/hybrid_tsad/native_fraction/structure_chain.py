"""Frozen detection chain. Local conditional laws and directional likelihood ratios."""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .anchored_probe import records
from .protected_eval import parent
from .peer_state_run import source_flat
from .peer_state import features, predictors, SPLITS
from .joint_trajectory import SEEDS, LOG2PI

OUT = Path("results/structured_innovation")
T = 8


def lag_matrix(lag):
    t = torch.arange(T, device=lag.device)
    return (t[:, None] - t[None, :] == lag[..., None, None]).float()


def frozen_law(net, flat, x):
    f, raw = features(net, x, True)
    b, center, ix, g, p, e, D, y = raw
    _, err, _, _ = predictors(f, raw, flat, x.new_zeros(10), "peer")
    tau = f.split(SPLITS, -1)[5]
    return (
        err,
        p[:, :, None] * tau[..., None, None],
        f.split(SPLITS, -1)[7][:, 0],
        ix,
        g,
        torch.full_like(ix, 4),
    )


def ideal_law(x):
    # Identify the prescribed four responses from H only. Audit the labels afterwards.
    n, _, c = x.shape
    h = x[:, :64]
    t = torch.arange(16, 64, device=x.device)
    sq = torch.stack(
        [
            (h[:, t, :, None] - 0.8 * h[:, t - lag, None, :]).square().mean(1)
            for lag in (4, 8, 16)
        ],
        -1,
    )
    sq.masked_fill_(
        torch.eye(c, device=x.device, dtype=torch.bool)[None, :, :, None], torch.inf
    )
    val, arg = sq.flatten(2).min(-1)
    rc = val.argsort(1)[:, :4]
    use = torch.zeros_like(val).scatter(1, rc, 1.0)
    ix = arg // 3
    lag = x.new_tensor([4, 8, 16], dtype=torch.long)[arg % 3]
    # The two specified normal-noise hypotheses are identified on the same historical interval.
    v = val.gather(1, rc).mean(1)
    levels = x.new_tensor([0.04, 0.4]).square()
    noise = levels[(v[:, None] / levels + levels.log()).argmin(1)]
    var = 1 - use + use * noise[:, None]
    p = torch.eye(8, device=x.device)[None, None, None] / var[:, :, None, None, None]
    t = torch.arange(64, 72, device=x.device)[None, None, :] - lag[:, :, None]
    history = x.mT.gather(1, ix[..., None].expand(-1, -1, 72)).gather(2, t)
    e = x[:, 64:].mT - 0.8 * use[..., None] * history
    return e, p, x.new_zeros(n, 1), ix, 0.8 * use, lag


def blocks(law):
    e, p, lp, ix, g, lag = law
    e, p, lp, g = e.double(), p.double(), lp.double(), g.double()
    L = lag_matrix(lag).double() * g[..., None, None]
    pe = (p @ e[:, :, None, :, None])[..., 0]
    q = (pe * e[:, :, None]).sum(-1)
    logdet = torch.linalg.slogdet(p).logabsdet
    joint = lp - 0.5 * (q - logdet + T * LOG2PI).sum(1)
    incoming = L.mT.unsqueeze(2) @ p

    def outgoing(v):
        ids = ix.reshape(*ix.shape, *([1] * (v.ndim - 2))).expand_as(v)
        return torch.zeros_like(v).scatter_add(1, ids, v)

    K = p + outgoing(incoming @ L.unsqueeze(2))
    h = pe - outgoing((incoming @ e[:, :, None, :, None])[..., 0])
    return joint, h, K


def readouts(law):
    joint, h, K = blocks(law)
    shift = torch.linalg.solve(K, h[..., None])[..., 0]
    cov = torch.linalg.inv(K)
    locN = 0.5 * ((h * shift).sum(-1) - torch.linalg.slogdet(K).logabsdet + T * LOG2PI)
    posterior = joint.log_softmax(-1)
    local = (posterior[:, None] + locN).logsumexp(-1) / T
    peerpost = (joint[:, None] + locN).softmax(-1)
    r = (peerpost[..., None] * shift).sum(2)
    var = (
        peerpost[..., None]
        * (cov.diagonal(dim1=-2, dim2=-1) + (shift - r[:, :, None]).square())
    ).sum(2)
    # Random signed shift in a constant or linear-ramp direction; unit noise-SD prior.
    directions = torch.stack(
        (torch.ones(T, device=h.device), torch.linspace(-1, 1, T, device=h.device))
    ).double()
    dot = torch.einsum("bcki,ui->bcku", h, directions)
    den = torch.einsum("bckij,ui,uj->bcku", K, directions, directions)
    by_dir = 0.25 * dot.square() / den - 0.5 * math.log(2)
    locbf = (posterior[:, None, :, None] + by_dir).logsumexp(2).logsumexp(
        -1
    ) - math.log(len(directions))
    sysbf = locbf.logsumexp(1) - math.log(h.size(1))
    nll = -joint.logsumexp(-1) / (T * h.size(1))
    return dict(
        local_nll=local,
        system_nll=nll,
        local_direction=locbf,
        system_direction=sysbf,
        residual=r,
        variance=var,
        posterior=posterior.exp(),
    )


@torch.no_grad()
def diagnose():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    metrics = []
    for seed in SEEDS:
        net, _ = parent("protected", seed, "source")
        flat = source_flat("peer", seed, "source")
        for bank, start in (("archived", 680001), ("resampled", 848021)):
            for lag in (4, 8, 16):
                for noise in (0.04, 0.4):
                    bins = {}
                    for view in ("clean", "weak", "propagated", "delay"):
                        x, idx = records(start, 96, lag, noise, view)
                        bi = torch.arange(len(x), device=x.device)
                        rc = idx[:, 4]
                        for name, law in (
                            ("generator", ideal_law(x)),
                            ("network", frozen_law(net, flat, x)),
                        ):
                            o = readouts(law)
                            err = o["residual"][bi, rc]
                            locvar = o["variance"][bi, rc]
                            match = (
                                (law[3][bi, rc] == idx[:, 0])
                                & (law[4][bi, rc] != 0)
                                & (law[5][bi, rc] == lag)
                            )
                            # Each retained value corresponds to a complete paired record.
                            cols = {
                                "mean_error": err.mean(1),
                                "rms_error": err.square().mean(1).sqrt(),
                                "mean_variance": locvar.mean(1),
                                "correct_edge_lag": match.float(),
                                "innovation_RMS": law[0][bi, rc]
                                .square()
                                .mean(1)
                                .sqrt(),
                                "direction_rank": (
                                    o["local_direction"]
                                    >= o["local_direction"][bi, rc, None]
                                ).sum(1),
                            }
                            for s in (
                                "local_nll",
                                "system_nll",
                                "local_direction",
                                "system_direction",
                            ):
                                vals = o[s] if s.startswith("system") else o[s][bi, rc]
                                cols[s] = vals
                                bins[name, s, view] = vals.cpu().numpy()
                            frame = pd.DataFrame(
                                {k: v.cpu().numpy() for k, v in cols.items()}
                            )
                            rows.append(
                                frame.assign(
                                    record=np.arange(start, start + len(x)),
                                    bank=bank,
                                    seed=seed,
                                    lag=lag,
                                    noise=noise,
                                    view=view,
                                    law=name,
                                )
                            )
                    for key in ("weak", "delay"):
                        neg = "clean" if key == "weak" else "propagated"
                        for (name, s, v), pos in bins.items():
                            if v != key:
                                continue
                            ctrl = bins[name, s, neg]
                            auc = roc_auc_score(
                                np.r_[np.ones(len(pos)), np.zeros(len(ctrl))],
                                np.r_[pos, ctrl],
                            )
                            metrics.append(
                                dict(
                                    bank=bank,
                                    seed=seed,
                                    lag=lag,
                                    noise=noise,
                                    contrast=key,
                                    law=name,
                                    stat=s,
                                    auc=auc,
                                    paired=(pos - ctrl).mean(),
                                )
                            )
    pd.concat(rows).to_csv(OUT / "chain_records.csv.gz", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "chain.csv", index=False)


if __name__ == "__main__":
    diagnose()
