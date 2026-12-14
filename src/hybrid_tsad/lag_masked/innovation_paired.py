"""Paired uncertainty for controlled system AUC. Resample whole backgrounds within strata."""

import numpy as np
import pandas as pd
from .innovation_train import OUT
from .guided_train import OUT as OLD


def auc_samples(a, cut, weights):
    # Exact weighted U statistic including ties via paired bootstrap multiplicities.
    n = a.shape[1]
    ref = a[:cut].ravel()
    pos = a[cut:].ravel()
    ix = ref.argsort()
    lo = np.searchsorted(ref[ix], pos, side="left")
    hi = np.searchsorted(ref[ix], pos, side="right")
    cum = np.pad(np.cumsum(weights[:, ix % n], axis=1, dtype=float), ((0, 0), (1, 0)))
    good = (cum[:, lo] + cum[:, hi]).reshape(len(weights), -1, n).sum(1) / 2
    return (good * weights).sum(1) / (len(ref) * len(pos))


def run():
    rng = np.random.default_rng(812672)
    rows = []
    for mode in ("weak", "balanced"):
        samples = {}
        draw = {}
        for k in range(6):
            for b in range(3) if mode == "balanced" else [0]:
                key = f"timing{b}" if mode == "balanced" else "confirm"
                for tag in ("D", "A", "B", "C", "B1", "regression"):
                    base = OUT if len(tag) == 1 else OLD
                    folder = tag + ("0" if tag == "regression" else "2025")
                    z = np.load(base / "mechanism" / folder / f"{k}.npz")[key]
                    n = z.shape[1]
                    key_id = b if mode == "balanced" else k
                    if key_id not in draw:
                        draw[key_id] = np.vstack(
                            (np.ones(n), rng.multinomial(n, np.ones(n) / n, size=500))
                        )
                    w = draw[key_id]
                    for readout in (
                        ["A2"] if tag == "regression" else ["A2", "official"]
                    ):
                        a = (
                            z[:, :, 5].max(-1)
                            if readout == "A2"
                            else z[:, :, 0].mean(-1)
                        )
                        samples.setdefault((tag, readout), []).append(
                            auc_samples(a, 1 if mode == "weak" else 2, w)
                        )
        data = {k: np.mean(part, 0) for k, part in samples.items()}
        for q in ("A2", "official"):
            d = data["D", q]
            diffs = {
                tag: d - val
                for (tag, rd), val in data.items()
                if rd == q and tag != "D"
            }
            diffs["interaction"] = d - data["C", q] - data["B", q] + data["A", q]
            if q == "A2":
                diffs["official_D"] = d - data["D", "official"]
            for name, v in diffs.items():
                lo, hi = np.quantile(v[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        task=mode,
                        read=q,
                        reference=name,
                        delta=v[0],
                        low=lo,
                        high=hi,
                        auc=d[0],
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "tables" / "paired_auc.csv", index=False)


if __name__ == "__main__":
    run()
