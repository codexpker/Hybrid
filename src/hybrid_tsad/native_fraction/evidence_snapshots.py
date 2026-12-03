"""Keep receiver-level innovations and direction matrices on the author host."""

import numpy as np
import pandas as pd
import torch
from .evidence_panels import panels
from .evidence_parts import OUT, extract
from .joint_trajectory import SEEDS
from .protected_eval import parent
from .train import W, digest
from ..left_multisource import target_inputs


@torch.no_grad()
def main():
    _, _, scaler, _ = target_inputs(W, "SWAT")
    reference = pd.read_csv(OUT / "swat_mapping.csv").sort_values("retained_index")
    assert len(reference) == len(scaler.scale_)
    reference["raw_units_per_model_unit"] = scaler.scale_
    reference.to_csv(OUT / "swat_units.csv", index=False)
    manifest = []
    for role, x, indices in panels():
        # Include a systematic sample across each sealed panel, independent of scores.
        order = np.linspace(0, len(x) - 1, min(32, len(x)), dtype=int)
        data = torch.as_tensor(x[order], device="cuda", dtype=torch.float32)
        for seed in SEEDS:
            m, _ = parent("protected", seed, "source")
            scores, aux = extract(m, data)
            e, p, log_scale, q, gamma, by, mass, vol, mix = aux
            vals = dict(
                index=indices[order],
                innovation=e.cpu().numpy(),
                base_precision=p.cpu().numpy(),
                multiplier=log_scale.exp().cpu().numpy(),
                Q=q.cpu().numpy(),
                posterior=gamma.cpu().numpy(),
                system_contribution=by.cpu().numpy(),
                exponential_mass=mass.cpu().numpy(),
                nll_volume=vol.cpu().numpy(),
                nll_mode_KL=mix.cpu().numpy(),
                **{k: v.cpu().numpy() for k, v in scores.items()},
            )
            if role.startswith("SWAT"):
                vals["innovation_sensor_units"] = (
                    vals["innovation"] * scaler.scale_[None, :, None]
                )
                vals["precision_sensor_units"] = (
                    vals["base_precision"] / scaler.scale_[None, :, None, None] ** 2
                )
                r = vals["innovation_sensor_units"]
                physical = np.einsum(
                    "bci,bcij,bcj->bc", r, vals["precision_sensor_units"], r
                )
                np.testing.assert_allclose(
                    physical[..., None] * vals["multiplier"],
                    vals["Q"],
                    rtol=2e-5,
                    atol=1e-6,
                )
            dst = OUT / "receiver_snapshots" / role / f"{seed}.npz"
            dst.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(dst, **vals)
            manifest.append(
                dict(
                    role=role,
                    seed=seed,
                    windows=len(order),
                    variables=x.shape[-1],
                    private_path=str(dst),
                    sha256=digest(dst),
                )
            )
    pd.DataFrame(manifest).to_csv(OUT / "snapshot_identity.csv", index=False)


if __name__ == "__main__":
    main()
