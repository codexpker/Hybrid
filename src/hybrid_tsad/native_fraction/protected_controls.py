"""Same-protected-parent public ablations. No target adaptation or checkpoint selection."""

import json
import math
import sys
import numpy as np
import torch
from .protected_eval import OUT, parent
from .joint_trajectory import SEEDS, LOG2PI, shift4, sender, score
from .train import ROOT, write, digest
from .revision_metrics import measure


def ratio(e, p, ld, logs, lp):
    q = (e.unsqueeze(-2) @ p @ e.unsqueeze(-1))[..., 0, 0, None] * logs.exp()
    n = lp - 0.5 * (q - ld[..., None] - 8 * logs + 8 * LOG2PI).sum(1)
    # Difference of log densities, computed via log posterior weights to avoid cancellation.
    return torch.logsumexp(
        n.log_softmax(-1)
        + torch.logsumexp(q / 4 - 4 * math.log(2), dim=1)
        - math.log(e.shape[1]),
        -1,
    ) / (8 * e.shape[1])


@torch.no_grad()
def run(inp, seed):
    ident = json.loads((inp / "identity.json").read_text())
    path = OUT / "controls" / inp.name / str(seed)
    receipt = path / "receipt.json"
    if receipt.exists():
        measure(receipt)
        return
    model, sha = parent("protected", seed, "source")
    x = torch.from_numpy(np.load(inp / "numeric.npy")).cuda()
    pp = ident["panels"]["public"]
    out = {}
    for a in range(*pp, 192):
        ends = torch.arange(a, min(a + 192, pp[1]), device="cuda")
        w = x[ends[:, None] - ident["origin"] + torch.arange(-71, 1, device="cuda")]
        b, c, _, edge, g, p, ld, desc = model.structure(w)
        y = w[:, 64:].mT
        e = y - c - g[..., None] * shift4(sender(y - b, edge))
        logs, lp = model.noise(desc)
        initial_log = torch.tensor([-0.2, 0.2], device=x.device)
        vals = {
            "no_peer": ratio(y - b, p, ld, logs, lp),
            "initial_noise": ratio(
                e,
                p,
                ld,
                4 * (initial_log / 4).tanh().expand_as(logs),
                torch.full_like(lp, -math.log(2)),
            ),
        }
        for k, v in vals.items():
            out.setdefault(k + "_public", []).append(v.cpu().numpy())
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path / "scores.npz", **{k: np.concatenate(v) for k, v in out.items()}
    )
    write(
        receipt,
        dict(
            task=inp.name,
            seed=seed,
            variant="protected_control",
            input=ident,
            parent=sha,
            bank=digest(path / "scores.npz"),
        ),
    )
    measure(receipt)


@torch.no_grad()
def mechanism():
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from .anchored_probe import records

    rows = []
    for seed in SEEDS:
        fitted, _ = parent("protected", seed, "source")
        rolling, _ = parent("rolling", seed, "source")
        for bank, start in (("archived", 680001), ("new_draw", 848021)):
            for lag in (4, 8, 16):
                for noise in (0.04, 0.4):
                    views = {}
                    for view in ("clean", "propagated", "delay", "weak"):
                        x, _ = records(start, 96, lag, noise, view)
                        b, c, _, ix, g, p, ld, desc = fitted.structure(x)
                        y = x[:, 64:].mT
                        e = y - c - g[..., None] * shift4(sender(y - b, ix))
                        logs, lp = fitted.noise(desc)
                        init = (
                            4 * (torch.tensor([-0.2, 0.2], device=x.device) / 4).tanh()
                        ).expand_as(logs)
                        base_lp = torch.full_like(lp, -math.log(2))
                        fr = rolling.features(x)
                        views[view] = {
                            "protected": ratio(e, p, ld, logs, lp),
                            "no_peer": ratio(y - b, p, ld, logs, lp),
                            "initial_noise": ratio(e, p, ld, init, base_lp),
                            "rolling": score(fr),
                        }
                    for pos, neg in [("delay", "propagated"), ("weak", "clean")]:
                        for arm, a in views[pos].items():
                            b = views[neg][arm]
                            rows.append(
                                dict(
                                    seed=seed,
                                    lag=lag,
                                    noise=noise,
                                    bank=bank,
                                    contrast=pos + "-" + neg,
                                    arm=arm,
                                    auc=roc_auc_score(
                                        np.r_[np.ones(96), np.zeros(96)],
                                        torch.cat([a, b]).cpu().numpy(),
                                    ),
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "control_probe.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        mechanism()
    elif sys.argv[1] == "collect":
        import pandas as pd

        paths = sorted((OUT / "controls").glob("*/*/metrics.csv"))
        if len(paths) != 90:
            raise RuntimeError(
                f"Expected 90 completed control banks; found {len(paths)}"
            )
        pd.concat([pd.read_csv(p) for p in paths], ignore_index=True).to_csv(
            OUT / "control_metrics.csv", index=False
        )
    else:
        shard, count = map(int, sys.argv[1:3])
        for seed in SEEDS:
            for task in sorted((ROOT / "inputs").iterdir())[shard::count]:
                run(task, seed)
