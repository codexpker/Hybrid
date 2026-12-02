"""Reuse archived numerical roles and exposure plans, without target labels."""

import numpy as np
import pandas as pd

from .train import W, ROOT, write, digest
from ..local_evidence_target import roles
from ..left_smd28_author import bindings


def prepare():
    df = pd.read_csv(W / "results/local_evidence_v1/published/entity.csv")
    for task in ["PSM", "SWAT", *sorted(bindings(W))]:
        out = ROOT / "inputs" / task
        if (out / "identity.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        x, org, pub, query, u, f = roles(W, task)
        panels = {}
        for panel, limits in (("public", pub), ("query", query)):
            row = df[(df.task == task) & (df.panel == panel) & (df.method == "Z")].iloc[
                0
            ]
            a, b = int(row.start), int(row.stop)
            assert limits[0] <= a < b <= limits[1]
            panels[panel] = [a, b]
        np.save(out / "numeric.npy", x.astype("float32"))
        np.savez_compressed(out / "plan.npz", u=u, **(f or {}))
        write(
            out / "identity.json",
            dict(
                origin=int(org),
                panels=panels,
                eligible=f is not None,
                numeric=digest(out / "numeric.npy"),
                plan=digest(out / "plan.npz"),
                channels=x.shape[1],
            ),
        )
        print(task, panels, flush=True)


if __name__ == "__main__":
    prepare()
