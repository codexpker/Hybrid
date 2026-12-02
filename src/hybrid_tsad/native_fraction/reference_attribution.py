"""Step-zero, selected weights and fixed historical-path interventions on normal records."""

import numpy as np
import pandas as pd
import torch
from .model import FractionalDensity
from .reference_model import OUT, parent, affine
from .reference_checks import record
from .revision_relation import relation


@torch.no_grad()
def main():
    old, _ = parent("old", 2025)
    new, _ = parent("full", 2025)
    torch.manual_seed(2025)
    initial = FractionalDensity(split_precision=True, aligned_mean=True).cuda().eval()
    rows = []
    for lag in [4, 8, 16]:
        for noise in [0.04, 0.4]:
            ws = np.stack([record(986310 + i, lag, noise, False)[0] for i in range(64)])
            h, y = torch.tensor(ws, device="cuda").transpose(1, 2).split([64, 8], -1)
            for stage, net in [
                ("old_initial", initial),
                ("old_selected", old),
                ("new_selected", new),
            ]:
                for aligned in (True, False):
                    net.aligned_mean = aligned
                    mu, s, p, _ = net.distribution(h)
                    e = y[:, 1] - mu[:, 1]
                    est, gate, risk, idx = (
                        affine(h)[:4] if stage == "new_selected" else relation(h)
                    )
                    rows.append(
                        dict(
                            lag=lag,
                            noise=noise,
                            stage=stage,
                            history_mean_on=aligned,
                            rmse=e.square().mean().sqrt().item(),
                            bias=e.mean().item(),
                            mean_sd=(
                                s[:, 1]
                                * torch.linalg.inv(p[:, 1])
                                .diagonal(dim1=-1, dim2=-2)
                                .sqrt()
                            )
                            .mean()
                            .item(),
                            historical_sender_correct=(idx[:, 1] == 0)
                            .float()
                            .mean()
                            .item(),
                            gate=gate[:, 1].mean().item(),
                            risk=risk[:, 1].mean().item(),
                        )
                    )
                net.aligned_mean = True
    pd.DataFrame(rows).to_csv(OUT / "attribution.csv", index=False)


@torch.no_grad()
def readout_controls():
    from sklearn.metrics import roc_auc_score
    from .reference_score import calibrated, features, local, pool

    rows = []
    for stage in ("old", "protected", "full"):
        net, _ = parent(stage, 2025)
        ref = calibrated(stage, 2025, "source", "fresh")
        for lag in (4, 8, 16):
            for noise in (0.04, 0.4):
                for transition in (False, True):
                    records = [
                        record(986310 + i, lag, noise, transition) for i in range(64)
                    ]
                    vals = []
                    for edit in range(5):
                        w = torch.tensor(
                            np.stack([r[edit] for r in records]), device="cuda"
                        )
                        receiver = local(features(net, w), ref)
                        vals.append((receiver[:, 1], pool(receiver)))
                    for pos, neg, name in [
                        (2, 1, "delay-propagated"),
                        (3, 0, "persistent-clean"),
                        (4, 0, "weak-clean"),
                    ]:
                        for j, unit in enumerate(("receiver", "system")):
                            a, b = vals[pos][j], vals[neg][j]
                            rows.append(
                                dict(
                                    stage=stage,
                                    lag=lag,
                                    noise=noise,
                                    transition=transition,
                                    contrast=name,
                                    unit=unit,
                                    auc=roc_auc_score(
                                        np.repeat([1, 0], len(a)), np.r_[a, b]
                                    ),
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "controlled_controls.csv", index=False)


@torch.no_grad()
def check_mean_changes():
    import json
    from .train import W, batches
    from .revision_tail import groups
    from ..left_smd28_author import bindings
    from .reference_score import features, score, calibrated

    normal = groups("SMD")
    machines = list(bindings(W))
    rows = []
    for role in ("fit", "select"):
        x = next(
            batches(
                [[normal[role][0][machines.index("machine-2-1")]]],
                np.random.default_rng(207712 if role == "fit" else 207713),
                64,
            )
        )
        h, y = x.transpose(1, 2).split((64, 8), -1)
        for v in ("old", "protected", "anchor", "full"):
            m, _ = parent(v, 2025)
            mu = m.distribution(h)[0]
            rows.append(
                dict(
                    task="machine-2-1",
                    role=role,
                    variant=v,
                    mse=(y - mu).square().mean().item(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "matched_extrapolation.csv", index=False)
    rows = []
    for seed in (2025, 2026, 2027):
        net, _ = parent("full", seed)
        ref = calibrated("full", seed, "source", "fresh")
        for task in ["PSM", "SWAT", *machines]:
            records = (
                normal["select"][0][machines.index(task)]
                if task in machines
                else groups(task)["select"][0][0]
            )
            x = next(batches([[records]], np.random.default_rng(76838), 64))
            f = features(net, x, True)
            h = x[:, :64].transpose(1, 2)
            s = (h.var(-1, correction=0, keepdim=True) + 0.01).sqrt()
            pred, gate, *_ = affine(h)
            a = gate * ((pred - pred.mean(-1, True)) / s).tanh()
            b = ((h[..., -8:] - h[..., -8:].mean(-1, True)) / s).tanh()
            design = (
                torch.stack((a - a.mean(-1, True), b - b.mean(-1, True)), -1)
                .cpu()
                .numpy()
            )
            baseline = score(f, np.zeros((6, 2)), ref)
            for mode, w in json.loads(
                (
                    OUT / "banks" / task / f"full_{seed}_adapt" / "receipt.json"
                ).read_text()
            )["weights"].items():
                g = np.tanh(f[..., 11:] @ np.asarray(w))
                shift = (design @ g[..., None])[..., 0]
                rows.append(
                    dict(
                        task=task,
                        seed=seed,
                        mode=mode,
                        standardized_mean_rms=np.mean(shift**2) ** 0.5,
                        score_abs_change=np.abs(
                            score(f, np.asarray(w), ref) - baseline
                        ).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "prediction_changes.csv", index=False)


if __name__ == "__main__":
    main()
    readout_controls()
    from sys import argv

    if "adapted" in argv:
        check_mean_changes()
