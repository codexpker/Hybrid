"""Join complete real records on their declared axes. Only aggregated material is released."""

import numpy as np
import pandas as pd

from .banks import jobs, seal
from .contrasts import aggregate_curves
from .design import TABLES, SEEDS, info, put
from .real import CACHE, AXIS


def main():
    batches = jobs()
    output = {}
    costs = []
    for task, ref, seg in batches:
        sub = CACHE / task
        record = info(sub / "complete.json")
        costs.append(
            dict(task=task, seconds=record["seconds"], panels=len(record["panels"]))
        )
        if not record["panels"]:
            assert seg and not seg.ranked
            continue
        for name in ["blocks", "metrics", "levels", "events_seed"]:
            f = sub / (name + ".csv")
            if f.exists():
                output.setdefault(name, []).append(
                    pd.read_csv(f, float_precision="round_trip")
                )
    put(TABLES / "cpu_seconds.csv", costs)
    frames = {k: pd.concat(v, ignore_index=True) for k, v in output.items()}
    assert len(frames["blocks"]) == 93 and len(frames["metrics"]) == 1116
    assert len(frames["levels"]) == 29 * 3 * 2 * 3
    for name, df in frames.items():
        df.to_csv(TABLES / (name + ".csv"), index=False)
    draws = []
    for (domain, panel), g in frames["blocks"].groupby(AXIS[:2]):
        xs = {}
        for r in g.itertuples():
            with np.load(CACHE / r.task / "resample.npz") as stored:
                x = stored[panel]
                assert x.shape == (2001, 3, 4)
                xs.setdefault(r.file, []).append(x)
        assert len(xs) == {"SKAB": 33, "SMD": 28}.get(domain, 1)
        for contrast, arr in aggregate_curves(xs).items():
            for i, seed in enumerate([*SEEDS, "mean"]):
                v = arr[:, i] if i < len(SEEDS) else arr.mean(1)
                lo, hi = (
                    (np.nan, np.nan)
                    if g["sparse"].all()
                    else np.quantile(v[1:], [0.025, 0.975])
                )
                draws.append(
                    dict(
                        domain=domain,
                        panel=panel,
                        statistic=contrast,
                        seed=seed,
                        AP=v[0],
                        lo=lo,
                        hi=hi,
                        files=len(xs),
                        segments=len(g),
                        fixed_segments=g["sparse"].sum(),
                    )
                )
    put(TABLES / "ap_intervals.csv", draws)
    print(
        "Collected",
        len(frames["metrics"]),
        "metric rows and",
        len(frames["events_seed"]),
        "event rows",
    )


if __name__ == "__main__":
    seal(True)
    main()
