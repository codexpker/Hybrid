"""Build figure summaries from licensed banks. No raw signal or point scores exported."""

from pathlib import Path
import hashlib
import sys
import pandas as pd
import numpy as np


def extract(index, out):
    s = pd.read_csv(index / "scores.csv")
    e = pd.read_csv(index / "events_seed.csv")
    meta = pd.read_csv(index / "metrics.csv")
    rows = []
    for task, begin, end, step in [
        ("PSM", 59400, 65400, 60),
        ("machine-3-3", 19150, 20050, 9),
        ("sk_48", 405, 905, 5),
    ]:
        for arm in ["DN-Read", "Clean-Read"]:
            curves = []
            for seed in [2025, 2026, 2027]:
                key = (s.task == task) & (s.seed == seed) & (s.arm == arm)
                (z,) = s.loc[key].itertuples()
                assert hashlib.sha256(Path(z.path).read_bytes()).hexdigest() == z.sha256
                x = np.load(z.path)["values"][:, :3]
                (rec,) = meta[
                    (meta.task == task)
                    & (meta.seed == seed)
                    & (meta.arm == arm)
                    & (meta.panel == "public")
                ].itertuples()
                assert rec.lo == z.start and rec.hi >= end
                x = x[: rec.hi - rec.lo]
                es = e[
                    (e.task == task)
                    & (e.seed == seed)
                    & (e.arm == arm)
                    & (e.panel == "public")
                ]
                labels = np.zeros(len(x), int)
                for row in es.itertuples():
                    labels[row.start - z.start : row.stop - z.start] = 1
                rank = []
                for j in range(3):
                    a = np.sort(x[labels == 0, j])
                    rank.append(
                        (
                            np.searchsorted(a, x[:, j])
                            + np.searchsorted(a, x[:, j], "right")
                        )
                        / (2.0 * len(a))
                    )
                y = np.stack(rank, axis=1)
                for row in es.itertuples():
                    np.testing.assert_allclose(
                        y[row.start - z.start : row.stop - z.start].mean(0),
                        [row.rank, row.own_rank, row.joint_rank],
                        atol=2e-7,
                    )
                curves.append(
                    y[begin - z.start : end - z.start].reshape(-1, step, 3).mean(1)
                )
            for i, vals in enumerate(np.mean(curves, axis=0)):
                rows.append(
                    [task, arm, begin + i * step, begin + (i + 1) * step, *vals]
                )
    pd.DataFrame(rows, columns="task arm first stop score own joint".split()).to_csv(
        out, index=False, float_format="%.7f"
    )


if __name__ == "__main__":
    extract(Path(sys.argv[1]), sys.argv[2])
