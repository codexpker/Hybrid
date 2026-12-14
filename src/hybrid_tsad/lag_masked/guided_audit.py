"""Paired uncertainty with base trajectories as sampling units."""

import numpy as np
import pandas as pd

from .guided_score import READS
from .guided_train import OUT


def read_pair(arm, seed, read, timing):
    rows = []
    for k in range(6):
        with np.load(OUT / "mechanism" / f"{arm}{seed}" / f"{k}.npz") as f:
            i = READS.index(read)
            z = f["timing2" if timing else "confirm"][:, :, i]
            s = (z.mean(-1) if i < 2 else z.max(-1)).astype(float)
            a, b = (s[:2], s[2:]) if timing else (s[:1], s[1:])
            pos, neg = np.sort(b.ravel()), np.sort(a.ravel())

            def ecdf(sorted_x, x):
                return (
                    0.5
                    * (
                        np.searchsorted(sorted_x, x)
                        + np.searchsorted(sorted_x, x, "right")
                    )
                    / len(sorted_x)
                )

            # Joint positive/negative influence per background. Shared timing seeds
            # across six conditions require clustering by seed across strata.
            left = ecdf(neg, b).mean(0)
            right = 1 - ecdf(pos, a).mean(0)
            phi = left + right - left.mean()
            cut = f["threshold"][1, i]
            net = (b > cut).mean(0) - (a > cut).mean(0)
            rows.append(np.stack([phi, net]))
    return np.stack(rows)


def main():
    rows = []
    for timing in [False, True]:
        pairs = {}
        for arm in ["frozen", "B0", "B1", "B2", "regression", "oracle"]:
            seeds = [0] if arm in ["regression", "oracle"] else [2025, 2026, 2027]
            for read in READS:
                if read == "official" and seeds == [0]:
                    continue
                pairs[arm, read] = np.mean(
                    [read_pair(arm, s, read, timing) for s in seeds], 0
                )
        for (arm, read), v in pairs.items():
            for key in [
                (arm, "A0"),
                (arm, "A1"),
                (arm, "channel"),
                ("B0", "A2"),
                ("B1", "A2"),
                ("regression", "A2"),
                ("frozen", "official"),
            ]:
                if key == (arm, read):
                    continue
                delta = v - pairs[key]
                se = (
                    delta.mean(0).std(-1, ddof=1) / np.sqrt(delta.shape[-1])
                    if timing
                    else np.sqrt(delta.var(-1, ddof=1).sum(0) / delta.shape[-1]) / 6
                )
                for metric, d, s in zip(["auc", "net"], delta.mean((0, 2)), se):
                    rows.append(
                        dict(
                            experiment="timing" if timing else "weak",
                            arm=arm,
                            read=read,
                            reference=key[0],
                            baseline=key[1],
                            metric=metric,
                            difference=d,
                            low=d - 1.96 * s,
                            high=d + 1.96 * s,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "paired.csv", index=False)


if __name__ == "__main__":
    main()
