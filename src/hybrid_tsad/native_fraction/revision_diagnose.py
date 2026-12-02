"""Frozen parent diagnostics. Generator identities stay inside this module."""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .evaluate import load
from .train import ROOT as OLD, W, normal_groups, batches
from .measure import labels
from ..normal_agreement_probe import simulate
from ..left_smd28_author import bindings
from ..trajectory_experiment import SWAT

OUT = Path("results/native_fraction_revision_v1")
OUT.mkdir(parents=True, exist_ok=True)


from .revision_relation import relation


def probe(net, label):
    plan = json.loads((W / "results/normal_agreement_v1/plan.json").read_text())[
        "simulation"
    ]
    rows = []
    for c, lag, seed in plan:
        if lag != 8:
            continue
        variants, _, (j, r) = simulate(c, lag, seed)
        for edit in ("clean", "propagated", "extra_delay", "weak", "weak_propagated"):
            v = variants[edit]
            w = torch.tensor(
                np.stack([v[t - 71 : t + 1] for t in range(len(v) - 32, len(v))]),
                device="cuda",
                dtype=torch.float,
            )
            h, y = w.transpose(1, 2).split((64, 8), -1)
            captured = []
            hook = net.decode.register_forward_hook(
                lambda mod, inputs, out: captured.append(out.detach())
            )
            mu, s, p, _ = net.distribution(h)
            hook.remove()
            lam = (3 * (captured[0].chunk(2, -1)[1][:, r] / 3).tanh()).exp()
            eig = torch.linalg.eigvalsh(p[:, r])
            err = y - mu
            loc_h = h[:, j, -8:]
            learned = (
                0.5
                * ((err / s).unsqueeze(-2) @ p @ (err / s).unsqueeze(-1))
                .flatten(2)
                .mean(-1)
                / 8
                - torch.linalg.slogdet(p).logabsdet / 16
                + s.squeeze(-1).log()
            )
            est, gate, risk, idx = relation(h)
            for mean, m in (("learned", mu[:, r]), ("oracle", loc_h)):
                for prec in ("learned", "oracle"):
                    e = y[:, r] - m
                    if prec == "learned":
                        z = e / s[:, r]
                        sc = (
                            (z.unsqueeze(1) @ p[:, r] @ z.unsqueeze(-1)).flatten()
                            - torch.linalg.slogdet(p[:, r]).logabsdet
                        ) / 16 + s[:, r, 0].log()
                    else:
                        sc = 0.5 * (e / 0.04).square().mean(-1) + np.log(0.04)
                    scores = learned.clone()
                    scores[:, r] = sc
                    rows.append(
                        dict(
                            model=label,
                            width=c,
                            lag=lag,
                            record=seed,
                            edit=edit,
                            mean=mean,
                            precision=prec,
                            receiver_score=sc.mean().item(),
                            system_score=scores.amax(-1).mean().item(),
                            min_eig=eig.min().item(),
                            max_eig=eig.max().item(),
                            old_shape_near_cap=(lam > 0.95 * np.exp(3))
                            .float()
                            .mean()
                            .item(),
                            hist_s=s[:, r, 0].mean().item(),
                            residual_rms=e.square().mean().sqrt().item(),
                            oracle_projection_rmse=(est[:, r] - loc_h)
                            .square()
                            .mean()
                            .sqrt()
                            .item(),
                            source_identification=(idx[:, r, 0] == j)
                            .float()
                            .mean()
                            .item(),
                            learned_sigma_min=(
                                s[:, r, 0]
                                / torch.linalg.eigvalsh(p[:, r])[:, -1].sqrt()
                            )
                            .mean()
                            .item(),
                            legacy_floor=(np.exp(-1.5) * s[:, r, 0]).mean().item(),
                            floor_above_noise=(s[:, r, 0] * np.exp(-1.5) > 0.04)
                            .float()
                            .mean()
                            .item(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"oracle_{label}.csv", index=False)
    out = []
    for keys, g in df.groupby(["width", "mean", "precision"]):
        for metric in ("receiver_score", "system_score"):
            p = g.pivot(index="record", columns="edit", values=metric)
            for pos, neg in [
                ("extra_delay", "propagated"),
                ("extra_delay", "clean"),
                ("weak", "weak_propagated"),
            ]:
                v = p[pos]
                u = p[neg]
                out.append(
                    dict(
                        width=keys[0],
                        mean=keys[1],
                        precision=keys[2],
                        readout=metric,
                        positive=pos,
                        negative=neg,
                        auc=roc_auc_score(
                            np.r_[np.ones(len(v)), np.zeros(len(u))], np.r_[v, u]
                        ),
                        gap=(v - u).mean(),
                    )
                )
    pd.DataFrame(out).to_csv(OUT / f"oracle_auc_{label}.csv", index=False)


def normal(net, tag, domains=("source", "SMD")):
    rows = []
    for domain in domains:
        groups = normal_groups(domain)
        for role in ("fit", "select"):
            items = (
                [("TEP", groups[role][0]), ("HAI", groups[role][1])]
                if domain == "source"
                else list(zip(bindings(W), ([x] for x in groups[role][0]), strict=True))
            )
            for name, records in items:
                x = next(
                    batches(
                        [records],
                        np.random.default_rng(207712 if role == "fit" else 207713),
                        64,
                    )
                )
                h, y = x.transpose(1, 2).split((64, 8), -1)
                mu, s, p, _ = net.distribution(h)
                eig = torch.linalg.eigvalsh(p)
                rel, gate, _, _ = relation(h)
                saved = []
                hook = net.decode.register_forward_hook(
                    lambda mod, inp, out: saved.append(out.detach())
                )
                net.distribution(h)
                hook.remove()
                spec = (3 * (saved[0].chunk(2, -1)[1] / 3).tanh()).exp()
                for kind, m in (
                    ("model", mu),
                    ("persistence", h[:, :, -1:]),
                    ("local_relation", gate * rel + (1 - gate) * h[:, :, -1:]),
                ):
                    e = (y - m) / s
                    q = (e.unsqueeze(-2) @ p @ e.unsqueeze(-1)).squeeze(-1).squeeze(-1)
                    rows.append(
                        dict(
                            model=tag,
                            domain=name,
                            role=role,
                            predictor=kind,
                            mse=(y - m).square().mean().item(),
                            standardized_mse=e.square().mean().item(),
                            mean_precision=eig.mean().item(),
                            min_eig=eig.min().item(),
                            max_eig=eig.max().item(),
                            near_old_spectral_cap=(spec > 0.95 * np.exp(3))
                            .float()
                            .mean()
                            .item(),
                            nll=(
                                (q - torch.linalg.slogdet(p).logabsdet) / 16
                                + s.squeeze(-1).log()
                            )
                            .mean()
                            .item(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / f"normal_{tag}.csv", index=False)


def swat(net):
    # Verify column placement directly against archived actual observations.
    raw = np.load(W / SWAT, mmap_mode="r")
    test_rows = np.arange(495100, 944800, 4379)
    columns = {}
    for chunk in pd.read_csv(W / "data/SWAT.csv", chunksize=1000000):
        sub = chunk[chunk.date.isin(test_rows + 1)]
        for name, grp in sub.groupby("cols"):
            columns.setdefault(name, {}).update(dict(zip(grp.date - 1, grp.data)))
    mapping = json.loads(
        (
            W
            / "preparations/left_multievent_mixed_u_20261111_v1/OFFICIAL_31_CHANNEL_MAPPING.json"
        ).read_text()
    )["mapping"]
    keep = sorted(
        (r for r in mapping if not r["removed"]), key=lambda r: r["retained_index"]
    )
    names = [r["raw_name"] for r in keep]
    assert len(names) == raw.shape[1]
    for i, key in enumerate(names):
        np.testing.assert_allclose(
            [columns[key][j] for j in test_rows],
            raw[test_rows, i],
            rtol=1e-5,
            atol=1e-5,
        )
    names = [k.strip() for k in names]
    inputs = OLD / "inputs/SWAT"
    spec = json.loads((inputs / "identity.json").read_text())
    x = torch.from_numpy(np.load(inputs / "numeric.npy")).cuda()
    lo, hi = spec["panels"]["public"]
    y = labels("SWAT")[lo:hi]
    times = np.where(np.diff(np.r_[0, y, 0]))[0].reshape(-1, 2)
    rows = []
    for e, (a, b) in enumerate(times):
        a += lo
        b += lo
        nxt = lo + times[e + 1, 0] if e + 1 < len(times) else hi
        prev = lo + times[e - 1, 1] if e else lo
        for phase, l, r in (
            ("before", max(prev, a - 64), a),
            ("onset", a, min(a + 64, b)),
            ("sustained", min(a + 64, b), b),
            ("recovery", b, min(b + 64, nxt)),
        ):
            if l >= r:
                continue
            ids = np.unique(np.linspace(l, r - 1, min(128, r - l), dtype=int))
            w = x[
                torch.tensor(ids - spec["origin"], device="cuda")[:, None]
                + torch.arange(-71, 1, device="cuda")
            ]
            st, _ = net(w)
            en = st[..., 0] / 16
            lg = st[..., 4]
            shape = -st[..., 3] / 16
            loss = en + lg + shape
            for k, name in enumerate(names):
                rows.append(
                    dict(
                        event=e,
                        phase=phase,
                        lo=l,
                        hi=r,
                        points=len(ids),
                        column=k,
                        name=name,
                        energy=en[:, k].mean().item(),
                        log_s=lg[:, k].mean().item(),
                        neg_logdet=shape[:, k].mean().item(),
                        nll=loss[:, k].mean().item(),
                        max_share=(loss.argmax(-1) == k).float().mean().item(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "swat_events.csv", index=False)


if __name__ == "__main__":
    with torch.no_grad():
        m, _ = load("adaptive", 2025, "source", "fresh")
        if sys.argv[1] == "swat":
            swat(m)
        else:
            probe(m, "old")
            normal(m, "old")
