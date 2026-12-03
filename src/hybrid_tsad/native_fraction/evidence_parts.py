"""Same-weight receiver evidence and exact posterior identity on the frozen trajectory law."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .anchored_probe import records
from .joint_trajectory import SEEDS, LOG2PI, sender, shift4
from .operating_probe import regime
from .protected_eval import parent
from .train import ROOT, write, digest

OUT = Path("results/normal_evidence")


def components(error, precision, ld, logs, lp):
    error, precision, ld, logs, lp = (
        t.double() for t in (error, precision, ld, logs, lp)
    )
    d = error.shape[1] * 8
    q = (error.unsqueeze(-2) @ precision @ error.unsqueeze(-1))[
        ..., 0, 0, None
    ] * logs.exp()
    det = ld[..., None] + 8 * logs
    logits = lp - 0.5 * (q - det + 8 * LOG2PI).sum(1)
    posterior = logits.log_softmax(-1)
    gamma = posterior.exp()
    energy = (gamma[:, None] * q).sum((1, 2))
    volume = -0.5 * (gamma[:, None] * det).sum((1, 2))
    mixing = (gamma * (posterior - lp)).sum(-1)
    nll = -logits.logsumexp(-1) / d
    torch.testing.assert_close(
        (energy / 2 + volume + mixing) / d + LOG2PI / 2, nll, rtol=2e-10, atol=2e-8
    )
    terms = posterior[:, None] + q / 4 - 4 * math.log(2) - math.log(d / 8)
    lr = terms.flatten(1).logsumexp(-1) / d
    logmass = terms.flatten(1).log_softmax(-1).reshape_as(q)
    by_receiver = (logmass.exp() * (terms - logmass)).sum(-1) / d
    torch.testing.assert_close(by_receiver.sum(-1), lr, rtol=1e-8, atol=1e-8)
    return dict(energy=energy, nll=nll, ratio=lr), (
        q,
        gamma,
        by_receiver,
        logmass.exp().sum(-1),
        volume / d,
        mixing / d,
    )


def extract(m, x, bypass=False):
    b, center, _, ix, g, p, ld, desc = m.structure(x)
    y = x[:, 64:].mT
    error = y - center - g[..., None] * shift4(sender(y - b, ix))
    logs, lp = m.noise(desc)
    scores, aux = components(error, p, ld, logs, lp)
    if bypass:
        ns, _ = components(y - b, p, ld, logs, lp)
        scores.update({"no_peer_" + k: v for k, v in ns.items()})
    return scores, (error, p, logs, *aux)


@torch.no_grad()
def probe():
    rows = []
    for seed in SEEDS:
        m, _ = parent("protected", seed, "source")
        for bank, start, ps in [
            ("archived", 680001, 721031),
            ("new_draw", 848021, 948031),
        ]:
            platforms, _ = regime(ps, 96)
            configs = [
                (lag, noise, 191, False) for lag in (4, 8, 16) for noise in (0.04, 0.4)
            ]
            for lag, noise, end, platform in configs + [
                (8, 0.1, i, True) for i in (120, 191)
            ]:
                views = {}
                for name in (
                    ("clean", "propagated", "violation")
                    if platform
                    else ("clean", "propagated", "delay", "weak")
                ):
                    x = (
                        platforms[name][:, end - 71 : end + 1]
                        if platform
                        else records(start, 96, lag, noise, name)[0]
                    )
                    scores, _ = extract(m, x, True)
                    views[name] = {k: v.cpu().numpy() for k, v in scores.items()}
                pairs = (
                    [("violation", "propagated"), ("propagated", "clean")]
                    if platform
                    else [("delay", "propagated"), ("weak", "clean")]
                )
                for a, b in pairs:
                    for k, v in views[a].items():
                        rows.append(
                            dict(
                                seed=seed,
                                bank=bank,
                                lag=lag,
                                noise=noise,
                                end=end,
                                family="platform" if platform else "response",
                                contrast=a + "-" + b,
                                score=k,
                                auc=roc_auc_score(
                                    np.r_[np.ones(len(v)), np.zeros(len(v))],
                                    np.r_[v, views[b][k]],
                                ),
                                paired=np.mean(v - views[b][k]),
                            )
                        )
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "mechanism.csv", index=False)


@torch.no_grad()
def system(inp, seed):
    m, sha = parent("protected", seed, "source")
    dst = OUT / "components" / inp.name / str(seed)
    cfg = json.loads((inp / "identity.json").read_text())
    if (dst / "receipt.json").exists():
        prev = json.loads((dst / "receipt.json").read_text())
        assert prev["parent"] == sha and prev["input"] == cfg
        assert prev["bank"] == digest(dst / "scores.npz")
        return
    data = torch.from_numpy(np.load(inp / "numeric.npy")).cuda()
    pp, qp = cfg["panels"]["public"], cfg["panels"]["query"]
    lo, hi = min(pp[0], qp[0]), max(pp[1], qp[1])
    storage = {}
    for a in range(lo, hi, 192):
        ends = torch.arange(a, min(a + 192, hi), device="cuda")
        x = data[(ends - cfg["origin"])[:, None] + torch.arange(-71, 1, device="cuda")]
        s, aux = extract(m, x)
        for k, v in s.items():
            storage.setdefault(k, []).append(v.cpu().numpy())
    arr = {}
    for k, chunks in storage.items():
        full = np.concatenate(chunks)
        for panel, (a, b) in (("public", pp), ("query", qp)):
            arr[k + "_" + panel] = full[a - lo : b - lo]
    from .protected_eval import OUT as archive

    with np.load(
        archive / "banks" / inp.name / f"protected_{seed}_source" / "scores.npz"
    ) as old:
        for k, v in (
            ("nll_public", "normal_NLL_public"),
            ("ratio_public", "Z_public"),
            ("ratio_query", "Z_query"),
        ):
            np.testing.assert_allclose(arr[k], old[v], rtol=0.001, atol=2e-5)
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "scores.npz", **arr)
    write(
        dst / "receipt.json",
        dict(
            task=inp.name,
            seed=seed,
            parent=sha,
            input=cfg,
            variant="frozen_components",
            bank=digest(dst / "scores.npz"),
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        probe()
    else:
        j, n = map(int, sys.argv[1:3])
        jobs = [(t, s) for t in sorted((ROOT / "inputs").iterdir()) for s in SEEDS]
        for task, seed in jobs[j::n]:
            system(task, seed)
