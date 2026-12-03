"""Evaluate sealed state substitutions and fixed-clean precision on all synthetic channels."""

import json, math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .coherent_trace import OUT


def metrics(q, scale, role):
    energy = np.log1p(np.maximum(0, q) / 8) / scale
    k = math.ceil(math.sqrt(q.shape[-1]))
    ix = np.argsort(-energy, axis=-1, kind="stable")[:, :k]
    kept = np.zeros_like(q)
    np.put_along_axis(kept, ix, np.take_along_axis(energy, ix, axis=1) / k, axis=1)
    return kept.sum(1), np.where(role < 4, kept, 0).sum(1)


def run(arm):
    from .operating_adapt import calibration

    manifests = json.loads((OUT / "traces" / arm / "manifest.json").read_text())[
        "records"
    ]
    frame = []
    for row in manifests:
        seed, bank, end, lag, noise, view = row["file"][:-4].split("_")
        seed = int(seed)
        folder = OUT / "traces" / arm
        scale = calibration(arm, seed, "source")
        with (
            np.load(folder / row["file"]) as v,
            np.load(
                folder / row["file"].replace("_" + view + ".npz", "_clean.npz")
            ) as clean,
        ):

            def qform(r, p):
                return np.einsum("...i,...ij,...j->...", r, p, r)

            for name, r, p in [
                ("deployed", v["residual"], v["precision"]),
                (
                    "aligned_sender_numerator",
                    v["residual"] + v["normal_substitution"],
                    v["precision"],
                ),
                ("clean_precision", v["residual"], clean["precision"]),
            ]:
                q = qform(r, p)
                system, drivers = metrics(q, scale, v["identity"])
                if name == "deployed":
                    np.testing.assert_allclose(
                        system, v["system"], atol=2e-5, rtol=2e-5
                    )
                for i in range(len(system)):
                    frame.append(
                        dict(
                            arm=arm,
                            seed=seed,
                            bank=bank,
                            end=int(end),
                            lag=int(lag),
                            noise=float(noise),
                            view=view,
                            record=i,
                            intervention=name,
                            system=system[i],
                            driver_contribution=drivers[i],
                            follower_contribution=system[i] - drivers[i],
                            local=np.log1p(q[i, v["affected"][i]] / 8) / scale,
                        )
                    )
    d = pd.DataFrame(frame)
    d.to_csv(OUT / f"{arm}_substitutions.csv.gz", index=False)
    rows = []
    for keys, g in d.groupby(["seed", "bank", "end", "lag", "noise", "intervention"]):
        neg = g[g.view == "propagated"]
        for pos, minus in [
            (g[g.view == "delay"], neg),
            (g[g.view == "violation"], neg),
            (neg, g[g.view == "clean"]),
            (g[g.view == "weak"], g[g.view == "clean"]),
        ]:
            if not len(pos):
                continue
            a = pos.sort_values("record")
            b = minus.sort_values("record")
            rows.append(
                dict(zip(["seed", "bank", "end", "lag", "noise", "intervention"], keys))
                | dict(
                    contrast=a.view.iloc[0] + "-" + b.view.iloc[0],
                    local=roc_auc_score(
                        np.repeat([1, 0], len(a)), np.r_[a.local, b.local]
                    ),
                    system=roc_auc_score(
                        np.repeat([1, 0], len(a)), np.r_[a.system, b.system]
                    ),
                    driver_share=a.driver_contribution.sum() / a.system.sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / f"{arm}_interventions.csv", index=False)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
