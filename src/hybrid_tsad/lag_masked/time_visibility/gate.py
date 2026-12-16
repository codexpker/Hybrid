"""Decision inputs before any public evaluation or continuation."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from ..balanced_interaction.design import DOC


def auc(a, b):
    a, b = a.ravel(), b.ravel()
    return (rankdata(np.r_[a, b])[len(a) :].mean() - (len(b) + 1) / 2) / len(a)


def directions(z):
    e, late, b, c = z
    return dict(
        auc=auc(z[:2], z[2:]),
        gEL=auc(e, b),
        gLE=auc(late, c),
        hEL=auc(late, b),
        hLE=auc(e, c),
        coordinated=z[:2].mean(),
        shifted=z[2:].mean(),
    )


def gate(root):
    records = []
    checks = []
    index = []
    for folder in sorted([*root.glob("real20??"), *root.glob("syn20??")]):
        idx = pd.read_csv(folder / "complete.csv")
        checks.append(pd.read_csv(folder / "checks.csv"))
        index.append(idx)
        assert len(idx) == 6 and idx.error.max() < 1e-5
        for item in idx.itertuples():
            with np.load(folder / f"{item.k}.npz") as z:
                for mode in (0, 1):
                    info = dict(kind=item.kind, seed=item.seed, mode=mode)
                    for b in range(3):
                        x = (
                            z[f"time{b}{mode}"][..., -1].mean(-1)
                            if mode
                            else z[f"time{b}_system"]
                        )
                        records.append(dict(**info, **directions(x)))
                    if item.k < 2:
                        c, p, v = z[f"platform{mode}"][..., -1].mean(-1)
                        records.append(
                            dict(
                                **info,
                                platform=auc(c, p),
                                violation=auc(p, v),
                                clean=c.mean(),
                                legal=p.mean(),
                            )
                        )
                    for which, (n, sx, sy, xx, xy, err) in enumerate(z[f"mom{mode}"]):
                        if which == 3:
                            records.append(
                                dict(
                                    **info,
                                    prior_hidden_rmse=np.sqrt(err / n),
                                    prior_hidden_slope=(xy - sx * sy / n)
                                    / (xx - sx * sx / n),
                                )
                            )
    scores = pd.DataFrame(records).groupby(["kind", "seed", "mode"]).mean().unstack()
    result = pd.concat(
        [
            scores.xs(m, axis=1, level=1).add_prefix(label)
            for m, label in ((0, "old_"), (1, "open_"))
        ]
        + [
            (scores.xs(1, axis=1, level=1) - scores.xs(0, axis=1, level=1)).add_prefix(
                "delta_"
            )
        ],
        axis=1,
    ).reset_index()
    base = pd.read_csv(DOC / "mechanisms.csv")
    base = base.query(
        "arm=='Normal' and task=='timing' and level=='system' and direction=='both' and read=='official'"
    )
    np.testing.assert_allclose(
        result.old_auc, base.sort_values(["kind", "seed"]).auc, atol=1e-10
    )
    for name, table in [
        ("checks", pd.concat(checks)),
        ("frozen", pd.concat(index)),
        ("gate", result),
    ]:
        table.to_csv(root / (name + ".csv"), index=False, lineterminator="\n")
    r = result[result.kind == "real"].filter(regex="^delta").T
    print(r.assign(mean=r.mean(axis=1)).round(6))
    print(
        result[["kind", "seed", "old_auc", "open_auc", "old_platform", "open_platform"]]
    )


if __name__ == "__main__":
    import sys

    gate(Path(sys.argv[1]))
