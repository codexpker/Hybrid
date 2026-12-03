"""Descriptive normal-source coverage under the archived split and revised reference."""

import numpy as np
import pandas as pd
import torch

from .response_envelope import OUT
from .operating_state import parent, SEEDS
from .revision_tail import groups
from .train import batches


@torch.no_grad()
def run():
    rows = []
    data = groups("source")
    for seed in SEEDS:
        old, _ = parent("increment_full", seed)
        model, _ = parent("envelope_full", seed)
        for half in ("early_fit", "late_fit", "select"):
            arrays = (
                data["select"]
                if half == "select"
                else [
                    [
                        a[: len(a) // 2] if half == "early_fit" else a[len(a) // 2 :]
                        for a in dom
                    ]
                    for dom in data["fit"]
                ]
            )
            rng = np.random.default_rng(872415)
            for repeat in range(8):
                for domain, x in zip(("TEP", "HAI"), batches(arrays, rng, 16)):
                    mu, b, p, h, *_ = old.parts(x)
                    m2, _, _, h2, *_ = model.parts(x)
                    r = x[:, 64:].mT

                    def energy(v, lv):
                        return (v[..., None, :] @ p @ v[..., None])[..., 0, 0] * (
                            -lv
                        ).exp()

                    raw = energy(mu - b, h)
                    q = energy(r - m2, h2)
                    rows.append(
                        dict(
                            seed=seed,
                            role=half,
                            domain=domain,
                            batch=repeat,
                            windows=len(x),
                            eligible_windows=sum(
                                len(a) - 71
                                for a in arrays[("TEP", "HAI").index(domain)]
                            ),
                            own_mse=float((r - b).square().mean()),
                            prior_mse=float((r - mu).square().mean()),
                            revised_mse=float((r - m2).square().mean()),
                            projected=float((raw > model.radius_sq).float().mean()),
                            q95=float(q.quantile(0.95)),
                            nll=float(
                                (
                                    (q - torch.linalg.slogdet(p).logabsdet + 8 * h2)
                                    / 16
                                ).mean()
                            ),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "source_coverage.csv", index=False)


@torch.no_grad()
def target_normals():
    from .anchored_cross import normals

    rows = []
    for task, x in normals():
        if task.startswith("source"):
            continue
        for seed in SEEDS:
            old, _ = parent("increment_full", seed)
            model, _ = parent("envelope_full", seed)
            mu, b, *_ = old.parts(x)
            revised = model.parts(x)[0]
            y = x[:, 64:].mT
            err = lambda m: float((y - m).square().mean())
            rows.append(
                dict(
                    task=task.split("-")[0]
                    if task.startswith(("PSM", "SWAT"))
                    else task,
                    seed=seed,
                    n=len(x),
                    own_mse=err(b),
                    peer_mse=err(mu),
                    projected_mse=err(revised),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "target_normal_prediction.csv", index=False)


@torch.no_grad()
def probe_support():
    from .anchored_probe import records
    from .operating_probe import regime
    from .response_envelope import multiplier

    out = []
    for bank, first, platform_seed in [
        ("archived", 680001, 721031),
        ("new_draws", 782849, 782851),
    ]:
        platforms, rc = regime(platform_seed, 96)
        cases = [
            ("platform", 8, 0.1, view, platforms[view][:, -72:], rc)
            for view in platforms
        ]
        for lag in (4, 8, 16):
            for noise in (0.04, 0.4):
                for view in ("clean", "propagated", "delay", "weak"):
                    x, ids = records(first, 96, lag, noise, view)
                    cases.append(("response", lag, noise, view, x, ids[:, 4]))
        for seed in SEEDS:
            old, _ = parent("increment_full", seed)
            new, _ = parent("envelope_full", seed)
            for name, lag, noise, view, x, receiver in cases:
                mu, b, p, h, *_ = old.parts(x)
                delta = mu - b
                energy = (delta[..., None, :] @ p @ delta[..., None])[..., 0, 0] * (
                    -h
                ).exp()
                fac = multiplier(energy, new.radius_sq)
                i = torch.arange(len(x), device=x.device)
                out.append(
                    dict(
                        bank=bank,
                        kind=name,
                        lag=lag,
                        noise=noise,
                        view=view,
                        seed=seed,
                        active=float((fac < 1).float().mean()),
                        receiver_active=float((fac[i, receiver] < 1).float().mean()),
                        receiver_factor=float(fac[i, receiver].mean()),
                        proposal_energy=float(energy[i, receiver].mean()),
                    )
                )
    pd.DataFrame(out).to_csv(OUT / "probe_support.csv", index=False)


if __name__ == "__main__":
    run()
    target_normals()
    probe_support()
