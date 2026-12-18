"""Common paired contrasts, using the same draw indices in both arms."""

import numpy as np
import pandas as pd
from .model import STATES, ROOT
from .scores import MAIN, DIRECT, COMPACT, ROLLBACK, TF

OUT = ROOT / "release"


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.15g")


def contrasts():
    p = [
        (MAIN, b)
        for b in [
            TF,
            COMPACT,
            DIRECT,
            "A-MS.ResMS",
            "DN-Read",
            "T0.ResMS",
            "AR16.Res16",
            "P",
            *ROLLBACK,
            "noOwn",
            "noJoint",
            "noBoth",
        ]
    ]
    p.extend(
        [
            ("bridge", "AR16.fixed"),
            ("AR-MS.fixed", "bridge"),
            (COMPACT, TF),
            (DIRECT, "AR16.Res16"),
            ("T0.ResMS", COMPACT),
            ("noBoth", "AR-MS.Cal"),
        ]
    )
    for kind in (".fixed", ".ResMS", ".raw"):
        for a, b in [
            ("A16", "T0"),
            ("AR16", "R16"),
            ("R16", "T0"),
            ("AR16", "A16"),
            ("A-MS", "A16"),
            ("AR-MS", "A-MS"),
            ("AR-MS", "AR16"),
        ]:
            p.append((a + kind, b + kind))
    for k in STATES:
        p.extend([(k + ".ResMS", k + s) for s in (".raw", ".Cal", ".fixed")])
        p.append((k + ".Cal", k + ".raw"))
    return list(dict.fromkeys(p))


def interval(x):
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return dict(lo=lo, hi=hi)


def rates(a, b, threshold):
    # Largest attainable FPR <= 5%, without splitting ties.
    a, b = a.ravel(), b.ravel()
    cut = np.sort(a)[-1 - len(a) // 20]
    return dict(
        fpr5=(a > cut).mean(),
        tpr_at=(b > cut).mean(),
        **(
            {}
            if threshold is None
            else dict(
                source_fpr=(a > threshold).mean(), source_tpr=(b > threshold).mean()
            )
        ),
    )
