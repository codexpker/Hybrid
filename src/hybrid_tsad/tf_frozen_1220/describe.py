"""Post-evaluation counts only. Inspect ties at the native upper bound, no new score."""

import numpy as np
import pandas as pd
from .freeze import p, D, real, OUT
from .paired import save


def run():
    assert p.read(OUT / "verification.json")["seal"] == p.digest(D / "sealed.json")
    a = np.load(D / "inputs.npz")
    rows = []
    for t, r in real.axis(2025, "public").items():
        d, f = real.domain(t), r["file"]
        truth = (
            pd.read_csv(real.RAW / f, sep=";", usecols=["anomaly"]).anomaly.to_numpy()
            if d == "SKAB"
            else np.asarray(real.labels(t))
        ) > 0
        c = np.r_[0, truth.cumsum()]
        m = a["m" + t]
        m = m[m[:, 8] >= 0]
        e = m[:, 0].astype(int)
        clear = c[e + 1] == c[e - 191]
        for mode, g in [("normal", clear), ("mixed", np.ones_like(clear))]:
            if not g.any():
                continue
            for i, model in enumerate(["W", "W1", "local_W", "local_W1"]):
                x = a["s" + t][g, :, i]
                rows.append(
                    dict(
                        domain=d,
                        record=t,
                        file=f,
                        model=model,
                        subset=mode,
                        n=len(x),
                        ceil_base=int((x[:, 0] == 1).sum()),
                        ceil_positive=int((x[:, 1] == 1).sum()),
                        ceil_negative=int((x[:, 2] == 1).sum()),
                        all_three=int((x == 1).all(1).sum()),
                        floor=int((m[g, 9] > m[g, 10]).sum()),
                    )
                )
    save("B_ceiling", rows)


if __name__ == "__main__":
    run()
