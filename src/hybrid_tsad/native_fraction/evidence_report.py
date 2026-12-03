"""Post-hoc SWaT system distributions and stored-snapshot arithmetic checks."""

import json
import numpy as np
import pandas as pd
from .evidence_parts import OUT
from .joint_trajectory import SEEDS, LOG2PI
from .measure import labels


def main():
    rows = []
    y = labels("SWAT")
    for seed in SEEDS:
        path = OUT / "components" / "SWAT" / str(seed)
        cfg = json.loads((path / "receipt.json").read_text())
        with np.load(path / "scores.npz") as z:
            for panel, (lo, hi) in cfg["input"]["panels"].items():
                end = np.arange(lo, hi)
                sums = np.r_[0, np.cumsum(y, dtype=np.int64)]
                masks = {
                    "end_normal": y[end] == 0,
                    "eight_normal": sums[end + 1] == sums[end - 7],
                    "footprint_normal": sums[end + 1] == sums[end - 71],
                    "end_event": y[end] != 0,
                }
                for score in ("ratio", "energy", "nll"):
                    a = z[score + "_" + panel]
                    normal = np.sort(a[masks["footprint_normal"]])
                    for name, mask in masks.items():
                        x = a[mask]
                        rank = (
                            normal.searchsorted(x, "left")
                            + normal.searchsorted(x, "right")
                        ) / (2 * len(normal))
                        rows.append(
                            dict(
                                seed=seed,
                                panel=panel,
                                condition=name,
                                n=len(x),
                                score=score,
                                median=np.median(x),
                                p95=np.quantile(x, 0.95),
                                p99=np.quantile(x, 0.99),
                                median_footprint_normal_percentile=np.median(rank),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "swat_system_distributions.csv", index=False)
    checks = []
    for p in sorted((OUT / "receiver_snapshots").glob("*/*.npz")):
        with np.load(p) as z:
            d = 8 * z["Q"].shape[1]
            e = (z["Q"] * z["posterior"][:, None]).sum((1, 2))
            err = np.max(
                np.abs(
                    z["nll"]
                    - (e / (2 * d) + z["nll_volume"] + z["nll_mode_KL"] + LOG2PI / 2)
                )
            )
            assert err < 1e-7
            checks.append(
                dict(
                    role=p.parent.name,
                    seed=p.stem,
                    windows=len(e),
                    max_identity_error=err,
                    median_energy_per_2d=np.median(e / (2 * d)),
                    median_volume=np.median(z["nll_volume"]),
                    median_kl_per_d=np.median(z["nll_mode_KL"]),
                )
            )
    pd.DataFrame(checks).to_csv(OUT / "decomposition_checks.csv", index=False)


if __name__ == "__main__":
    main()
