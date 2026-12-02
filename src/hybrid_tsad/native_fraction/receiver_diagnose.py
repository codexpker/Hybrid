"""Fixed-parameter diagnosis on archived normal records and stratified numeric QUERY endpoints."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from .reference_model import affine, parent, OUT as ARCH
from .reference_score import calibrated, features, local, pool, energy
from .reference_checks import record
from .train import ROOT, batches, W
from .revision_tail import groups
from ..left_smd28_author import bindings

OUT = Path("results/receiver_conditional_v1")


@torch.no_grad()
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    net, _ = parent("full", 2025)
    ref = calibrated("full", 2025, "source", "fresh")
    rows = []
    ctrl = []
    for mode in ("hard", "risk"):
        net.estimate_relation = lambda h: affine(h, mode == "hard")[:4]
        r = groups("SMD")["fit"][0][list(bindings(W)).index("machine-2-1")]
        x = next(batches([[r]], np.random.default_rng(207712), 64))
        h, y = x.transpose(1, 2).split([64, 8], -1)
        mu = net.distribution(h)[0]
        g = net.estimate_relation(h)[1]
        rows.append(
            dict(
                mode=mode,
                task="machine-2-1",
                mse=(mu - y).square().mean().item(),
                failure_gate=g[48, 5].item(),
                failure_mse=(mu - y)[48, 5].square().mean().item(),
            )
        )
        for noise in [0.04, 0.4]:
            rec = [record(986310 + i, 8, noise, False) for i in range(64)]
            scores = []
            for j in (0, 1, 2):
                x = torch.tensor(np.stack([r[j] for r in rec]), device="cuda")
                receiver_score = local(features(net, x), ref)
                scores.append((receiver_score[:, 1], pool(receiver_score)))
                if j == 0:
                    h, y = x.transpose(1, 2).split([64, 8], -1)
                    mu = net.distribution(h)[0]
                    rows.append(
                        dict(
                            mode=mode,
                            task=f"lag8_{noise}",
                            mse=(mu[:, 1] - y[:, 1]).square().mean().item(),
                            gate=net.estimate_relation(h)[1][:, 1].mean().item(),
                        )
                    )
            for i, key in enumerate(["local", "system"]):
                ctrl.append(
                    dict(
                        mode=mode,
                        noise=noise,
                        readout=key,
                        auc=roc_auc_score(
                            np.repeat([0, 1], 64), np.r_[scores[1][i], scores[2][i]]
                        ),
                    )
                )
    del net.estimate_relation
    pd.DataFrame(rows).to_csv(OUT / "gate.csv", index=False)
    pd.DataFrame(ctrl).to_csv(OUT / "gate_delay.csv", index=False)
    rows = []
    for inp in sorted((ROOT / "inputs").iterdir()):
        ident = json.loads((inp / "identity.json").read_text())
        a, b = ident["panels"]["query"]
        t = np.linspace(a, b - 1, 256, dtype=int) - ident["origin"]
        x = torch.tensor(
            np.load(inp / "numeric.npy", mmap_mode="r")[t[:, None] + np.arange(-71, 1)],
            device="cuda",
        )
        f = features(net, x, True).astype(float)
        h, y = x.transpose(1, 2).split([64, 8], -1)
        mu, s, p, _ = net.distribution(h)
        r = (y - mu) / s
        dc = (p @ r[..., None]).sum((-1, -2)).square() / p.sum((-1, -2))
        q = f[..., 0]
        g = f[..., 7:11].reshape(*q.shape, 2, 2)
        cross = f[..., 5:7]
        change = (
            cross[..., None, :]
            @ np.linalg.pinv(g, hermitian=True, rcond=1e-5)
            @ cross[..., None]
        )[..., 0, 0]
        # Maximal improvement over both independent bounded gains (supremum
        # ignores the additional sharing of gain coefficients across windows).
        inv = np.linalg.pinv(g, hermitian=True, rcond=1e-5)
        unconstrained = (inv @ cross[..., None])[..., 0]
        candidates = [unconstrained.clip(-1, 1), np.zeros_like(cross)]
        for dim in (0, 1):
            other = 1 - dim
            for edge in (-1, 1):
                beta = np.zeros_like(cross)
                beta[..., dim] = edge
                beta[..., other] = (
                    (cross[..., other] - g[..., other, dim] * edge)
                    / np.maximum(g[..., other, other], 1e-12)
                ).clip(-1, 1)
                candidates.append(beta)
        bound = np.maximum.reduce(
            [
                (2 * cross * z).sum(-1)
                - (z[..., None, :] @ g @ z[..., None])[..., 0, 0]
                for z in candidates
            ]
        )
        base = local(f, ref)
        top = base.argmax(1)
        ix = np.arange(len(x))
        path = ARCH / "banks" / inp.name / "full_2025_adapt"
        for mode, w in json.loads((path / "receipt.json").read_text())[
            "weights"
        ].items():
            updated = f.copy()
            updated[..., 0] = energy(f, np.asarray(w))[0]
            new = local(updated, ref)
            rows.append(
                dict(
                    task=inp.name,
                    mode=mode,
                    windows=len(x),
                    top_energy=q[ix, top].mean(),
                    top_dc_energy=dc.cpu().numpy()[ix, top].mean(),
                    top_shape_energy=(q - dc.cpu().numpy())[ix, top].mean(),
                    top_reducible_energy=change[ix, top].mean(),
                    top_box_reducible_energy=bound[ix, top].mean(),
                    top_changeable_fraction=(
                        bound[ix, top] / np.maximum(q[ix, top], 1e-12)
                    ).mean(),
                    previous_top_mean_rank=(
                        1 + (new > new[ix, top, None]).sum(1)
                    ).mean(),
                    top_realized_energy_reduction=(q - updated[..., 0])[ix, top].mean(),
                    top_score_before=base[ix, top].mean(),
                    top_score_after=new[ix, top].mean(),
                    top_identity_retained=(new.argmax(1) == top).mean(),
                    system_rank_corr=spearmanr(pool(base), pool(new)).statistic,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "old_span.csv", index=False)


if __name__ == "__main__":
    run()
