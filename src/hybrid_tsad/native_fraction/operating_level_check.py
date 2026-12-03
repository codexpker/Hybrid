"""Normal-only diagnostics inside and outside the previous source interval."""

import json
import pandas as pd
import torch
from .operating_state import OUT, SEEDS, parent
from .operating_adapt import evaluate, extract
from .anchored_cross import normals
from .receiver_score import simple


@torch.no_grad()
def run():
    rows = []
    nr, _ = simple("source")
    for name, x in normals():
        task = name.split("-")[0] if name.startswith(("PSM", "SWAT")) else name
        if name.startswith("source"):
            continue
        hist = x[:, :64].transpose(1, 2)
        ls = (hist.var(-1, correction=0) + 0.01).log() / 2
        bounds = nr.bounds[torch.bucketize(ls.contiguous(), nr.cuts)]
        y = x[:, 64:].mean(1)
        outside = (y < bounds[..., 0]) | (y > bounds[..., 1])
        for seed in SEEDS:
            p = OUT / "banks" / task / f"adaptive_{seed}_source" / "receipt.json"
            receipt = json.loads(p.read_text())
            weights = {"Z": [0.0] * 36, **receipt["weights"]}
            m, _ = parent("adaptive", seed)
            f = extract(m, x)
            z = torch.zeros(36, device=x.device)
            _, base, _, _ = evaluate(f, z, True)
            # Exactly the Frobenius norm of d level/d B at B=0.
            deriv = (
                f[..., 21:25].norm(dim=-1) * (1 + f[..., :4].square().sum(-1)).sqrt()
            )
            for mode, ww in weights.items():
                w = torch.tensor(ww, device=x.device)
                q, level, a, g = evaluate(f, w, True)
                for label, mask in [("inside", ~outside), ("outside", outside)]:
                    if mask.any():
                        err = (level - y).abs()[mask]
                        rows.append(
                            dict(
                                task=task,
                                seed=seed,
                                mode=mode,
                                group=label,
                                n=int(mask.sum()),
                                mae=float(err.mean()),
                                p95_error=float(torch.quantile(err, 0.95)),
                                mean_shift=float((level - base)[mask].abs().mean()),
                                predicted_outside=float(
                                    (
                                        (level < bounds[..., 0])
                                        | (level > bounds[..., 1])
                                    )[mask]
                                    .float()
                                    .mean()
                                ),
                                nonzero_level_gradient_at_Z=float(
                                    (deriv[mask] > 1e-8).float().mean()
                                ),
                                alpha_change=float(
                                    (a - evaluate(f, z, True)[2])
                                    .abs()
                                    .mean(-1)[mask]
                                    .mean()
                                ),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "level_checks.csv", index=False)


if __name__ == "__main__":
    run()
