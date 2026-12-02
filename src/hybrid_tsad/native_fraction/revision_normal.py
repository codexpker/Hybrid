"""Device-stratified normal diagnostics, including final vs selected N states."""

import pandas as pd
import numpy as np
import torch
from .revision_diagnose import normal
from .revision import parent, OUT
from .revision_tail import calibrate, bucket
from .train import normal_groups, batches, W
from ..left_smd28_author import bindings


@torch.no_grad()
def run():
    for init in ("fresh", "source"):
        net, _ = parent("full", 2025, "SMD", init)
        path = OUT / "models/SMD" / f"full_2025_{init}"
        for state in ("selected", "final"):
            net.load_state_dict(torch.load(path / (state + ".pt"), weights_only=True))
            normal(net, f"SMD_N_{init}_{state}", ("SMD",))
    rows = []
    for seed in (2025, 2026, 2027):
        net, _ = parent("full", seed)
        ref = calibrate("full", seed, "source", "fresh")
        for d in ("PSM", "SWAT", "SMD"):
            records = normal_groups(d)["select"][0]
            names = list(bindings(W)) if d == "SMD" else [d]
            for name, rec in zip(names, records, strict=True):
                w = next(batches([[rec]], np.random.default_rng(89714), 128))
                z = net(w)[0].cpu().numpy()
                med, lo, hi = np.moveaxis(bucket(z, ref), -1, 0)
                value = np.log1p(z[..., 0] / 8) - med
                rows.append(
                    dict(
                        task=name,
                        seed=seed,
                        windows=len(z),
                        receivers=z.shape[1],
                        lower=float((value < -lo).mean()),
                        upper=float((value > hi).mean()),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "target_normal_coverage.csv", index=False)


if __name__ == "__main__":
    run()
