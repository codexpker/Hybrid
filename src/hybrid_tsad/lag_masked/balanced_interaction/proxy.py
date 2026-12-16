"""Within-trajectory and pooled discrimination on unused normal source quartets."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from ..time_generic_attribution.design import digest, info
from ..time_generic_attribution.contrasts import split
from .design import NAMES, TABLES
from .quartets import folder
from .score import endpoints


def quantiles(x):
    return dict(
        mean=x.mean(),
        median=np.median(x),
        sd=x.std(ddof=1),
        p05=np.quantile(x, 0.05),
        p25=np.quantile(x, 0.25),
        p75=np.quantile(x, 0.75),
        p95=np.quantile(x, 0.95),
        p99=np.quantile(x, 0.99),
    )


def statistics(cells):
    n = len(cells)
    assert cells.shape == (n, 4)
    el, le = (cells[:, 2:] - cells[:, :2]).T
    D = 0.5 * (el + le)
    for direction, (s, n0) in split(cells.T).items():
        v = {"both": D, "EL-EE": el, "LE-LL": le}[direction]
        y = (np.arange(s.shape[0]) >= n0).repeat(n).astype(int)
        yield dict(
            direction=direction,
            count=n,
            **quantiles(v),
            win=(v > 0).mean(),
            tie=(v == 0).mean(),
            both_win=((el > 0) & (le > 0)).mean(),
            opposed=(el * le < 0).mean(),
            auc=roc_auc_score(y, s.ravel()),
            ap=average_precision_score(y, s.ravel()),
        )


def main():
    records = []
    metrics = []
    risks = []
    banks = []
    for c in endpoints():
        sha = c.identity()
        meta = info(c.proxy.with_suffix(".json"))
        assert meta["model"] == sha and meta["sha"] == digest(c.proxy)
        banks.append(
            dict(
                **c.meta,
                model=sha,
                path=c.proxy.as_posix(),
                sha256=meta["sha"],
                seconds=meta["seconds"],
            )
        )
        with np.load(c.proxy) as data:
            for d in c.sources:
                for role in ("seen", "held"):
                    name = NAMES[d] + "_" + role
                    p = folder(d, role)
                    assert meta["inputs"][name] == digest(p / "done.json")
                    idx = pd.read_csv(p / "index.csv")
                    a = data[name].astype(float)
                    assert a.shape == (len(idx), 4, 5, 3)
                    ids = dict(**c.meta, source=NAMES[d], role=role)
                    f = a.mean(2)
                    score = f[:, :, 0]
                    raw = idx[["q", "delta", "receiver", "record", "group"]].copy()
                    raw[["EE", "LL", "EL", "LE"]] = score
                    raw["g_EL"], raw["g_LE"] = (score[:, 2:] - score[:, :2]).T
                    raw["D"] = (raw.g_EL + raw.g_LE) / 2
                    # Apply both registered objectives to identical frozen scores, view by view.
                    # This measures the Jensen gap, not a new deployment score.
                    scale = info(c.base / "calibration.json")["scale"][
                        c.sources.index(d)
                    ]
                    s = a[:, :, :, 0].transpose(0, 2, 1)
                    residual = 1 + (s[:, :, None, :2] - s[:, :, 2:, None]) / scale
                    lp = np.logaddexp(0, residual).mean((2, 3))
                    li = np.logaddexp(0, residual.mean((2, 3)))
                    assert (lp + 1e-12 >= li).all()
                    raw["jensen_gap"] = (lp - li).mean(1)
                    raw["held_pair_loss"] = lp.mean(1)
                    raw["held_interaction_loss"] = li.mean(1)
                    raw["own_MSE"] = f[:, :2, 1].mean(1)
                    raw["joint_MSE"] = f[:, :2, 2].mean(1)
                    records.append(raw.assign(**ids))
                    for delta in [0, *sorted(idx.delta.unique())]:
                        use = (
                            idx.delta.to_numpy() == delta
                            if delta
                            else np.ones(len(idx), bool)
                        )
                        sub = score[use]
                        metrics.extend(
                            dict(**ids, offset=delta, **r) for r in statistics(sub)
                        )
                        own, joint = f[use, :2, 1].mean(), f[use, :2, 2].mean()
                        risks.append(
                            dict(
                                **ids,
                                offset=delta,
                                **quantiles(sub[:, :2].ravel()),
                                own_mse=own,
                                jensen_gap=raw.jensen_gap.to_numpy()[use].mean(),
                                joint_mse=joint,
                                gain=own - joint,
                                cross_mse=f[use, 2:, 2].mean(),
                                diagonal_distance=np.abs(sub[:, 1] - sub[:, 0]).mean(),
                                cross_distance=np.abs(sub[:, 2] - sub[:, 3]).mean(),
                            )
                        )
    for name, df in [
        ("source_scores", pd.concat(records, ignore_index=True)),
        ("source", pd.DataFrame(metrics)),
        ("source_risk", pd.DataFrame(risks)),
        ("source_banks", pd.DataFrame(banks)),
    ]:
        df.to_csv(TABLES / (name + ".csv"), index=False)
        print(name, len(df))


if __name__ == "__main__":
    main()
