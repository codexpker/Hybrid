"""Post-seal evaluation. Run CPU-only. One row per condition, seed and endpoint."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .data import digest
from .guided_score import READS
from .guided_train import OUT
from .weak_readout import STRATA


def compare(normal, edited, cut):
    n = len(normal)
    pos = np.asarray(edited).reshape(-1)
    y = np.r_[np.zeros(n), np.ones(len(pos))]
    s = np.r_[normal, pos]
    w = np.r_[np.ones(n), np.full(len(pos), n / len(pos))]
    fp, tp, _ = roc_curve(y, s, sample_weight=w, drop_intermediate=False)
    hit = (pos > cut).mean()
    fa = (normal > cut).mean()
    return dict(
        auc=roc_auc_score(y, s, sample_weight=w),
        ap=average_precision_score(y, s, sample_weight=w),
        fpr=fa,
        tpr=hit,
        net=hit - fa,
        tpr5=np.interp(0.05, fp, tp),
        gap=pos.mean() - normal.mean(),
    )


def levels(local, r, idx):
    selected = local[:, :, idx]
    return dict(
        local=selected[:, np.arange(len(r)), r],
        system=(selected.mean(-1) if idx < 2 else selected.max(-1)),
    )


def mechanism(pair):
    folder, k = pair
    lag, sig = STRATA[k]
    name = folder.name
    arm = name[:-4] if name.endswith(("2025", "2026", "2027")) else name[:-1]
    seed = int(name[len(arm) :])
    rows = [[] for _ in range(5)]
    base = dict(arm=arm, seed=seed, lag=lag, noise=sig)
    with np.load(folder / f"{k}.npz") as f:
        v = f["prediction"].sum(0, dtype=float)
        n, sx, xx, sy, xy, _, err = v[:7]
        pred = dict(
            visible_rmse=np.sqrt(err / n),
            missing_rmse=np.sqrt(v[13] / v[7]),
            gain=(xy - sx * sy / n) / (xx - sx * sx / n),
            visible=n / (n + v[7]),
        )
        if "attention" in f:
            t = f["attention"].sum(0)
            pred.update(
                legal=t[0] / (len(f["attention"]) * 5),
                pair=t[1] / t[0],
                sender=t[2] / t[0],
                delay=t[3] / t[0],
            )
        rows[0].append(dict(**base, **pred))
        for key in ("test", "confirm"):
            order = f[key + "_order"]
            d = f[key]
            for i, read in enumerate(READS):
                if not i and arm in ("regression", "oracle"):
                    continue
                best = d[:, :, i].argmax(-1)
                bydriver = (best[0, :, None] == order[:, :4]).any(-1)
                alarm = d[0, :, i].max(-1) > f["threshold"][1, i]
                for level, s in levels(d, order[:, 4], i).items():
                    cut = f["threshold"][int(level == "system"), i]
                    for sign, edited in (
                        ("positive", s[1]),
                        ("negative", s[2]),
                        ("both", s[1:]),
                    ):
                        rows[1].append(
                            dict(
                                **base,
                                bank=key,
                                read=read,
                                level=level,
                                sign=sign,
                                cut=cut,
                                **compare(s[0], edited, cut),
                            )
                        )
                if i >= 2:
                    rows[2].append(
                        dict(
                            **base,
                            bank=key,
                            read=read,
                            driver_top=bydriver.mean(),
                            n=len(order),
                            alarms=alarm.sum(),
                            driver_alarm=(bydriver & alarm).sum(),
                            localized=(best[1:] == order[:, 4]).mean(),
                        )
                    )
        rel = f["reliability"]
        for low, high in ((0, 0.05), (0.05, 0.5), (0.5, 1.01)):
            valid = (rel >= low) & (rel < high)
            if not valid.any():
                continue
            for i, read in enumerate(READS[2:]):
                a = f["calibration"][:, i][valid]
                for li, length in enumerate((1, 2, 4, 8, 16, 32)):
                    sd, z = a[:, li].T
                    rows[3].append(
                        dict(
                            **base,
                            read=read,
                            length=length,
                            low=low,
                            high=high,
                            n=len(sd),
                            residual8_rms=np.mean(f["rmse8"][valid] ** 2) ** 0.5,
                            scale=sd.mean(),
                            mean=z.mean(),
                            rms=np.mean(z**2) ** 0.5,
                            tail=(np.abs(z) > 1.96).mean(),
                        )
                    )
        for b in range(3):
            inputs = f[f"timing{b}"]
            for i, read in enumerate(READS):
                if not i and arm in ("regression", "oracle"):
                    continue
                for level, s in levels(inputs, f[f"receiver{b}"], i).items():
                    ee, ll, el, le = s
                    v = compare(s[:2].ravel(), s[2:].ravel(), np.inf)
                    rows[4].append(
                        dict(
                            **base,
                            bank=b,
                            read=read,
                            level=level,
                            auc=v["auc"],
                            ap=v["ap"],
                            interaction=(el + le - ee - ll).mean(),
                            early=compare(ee, el, np.inf)["auc"],
                            late=compare(ll, le, np.inf)["auc"],
                            win=(el + le > ee + ll).mean(),
                        )
                    )
    return rows


def mechanisms():
    with ProcessPoolExecutor(8) as pool:
        tables = list(
            pool.map(
                mechanism,
                [
                    (f.parent, k)
                    for f in (OUT / "mechanism").glob("*/done.json")
                    for k in range(6)
                ],
            )
        )
    for name, ls in zip(
        ["prediction", "weak", "location", "calibration", "timing"], zip(*tables)
    ):
        pd.DataFrame([r for g in ls for r in g]).to_csv(
            OUT / (name + ".csv"), index=False
        )


def real(path):
    from ..native_fraction.measure import labels
    from .external_common_axis import subset_metrics

    d = json.loads(path.read_text())
    seed, arm, mode, task = [d[k] for k in ("seed", "arm", "mode", "task")]
    dest = path.with_suffix(".csv")
    if dest.exists():
        return
    bank = path.with_suffix(".npz")
    assert digest(bank) == d["bank"]
    z = np.load(bank)["scores"]
    truth = labels(task)
    rows = []
    for panel, (a, b) in d["panels"].items():
        if panel != "query" and mode != "Z":
            continue
        index = np.arange(a, b)
        data = z[a - d["start"] : b - d["start"]]

        def row(arm, stage, perm, read, values, cut, sha):
            m = subset_metrics(index, values, truth, a, b)
            y = truth[a:b] > 0
            if np.isfinite(cut):
                m.update(
                    cut=cut, fpr=(values[~y] > cut).mean(), tpr=(values[y] > cut).mean()
                )
            rows.append(
                dict(
                    seed=seed,
                    arm=arm,
                    mode=stage,
                    task=task,
                    panel=panel,
                    start=a,
                    end=b,
                    bank=sha,
                    permission=perm,
                    read=read,
                    **m,
                )
            )

        for j in range(data.shape[1]):
            for i, key in enumerate(READS):
                if j and i < 2:
                    continue
                row(
                    arm,
                    mode,
                    ("source", "target")[j],
                    key,
                    data[:, j, i],
                    d["thresholds"][j][i],
                    d["bank"],
                )
        if arm != "C":
            continue
        for old in ["Z", "S", "U"] if seed == 2025 and panel == "query" else ["Z"]:
            root = Path("results/lag_masked_range_restoration_v1/banks")
            if seed != 2025 or (old != "Z" and task.startswith("machine")):
                root = Path("results/lag_masked_range_confirmation_v1/banks") / str(
                    seed
                )
            prev = root / "C" / task / old
            meta = json.loads((prev / "receipt.json").read_text())
            assert meta["input"]["panels"][panel] == [a, b]
            assert meta["bank"] == digest(prev / "scores.npz")
            values = np.load(prev / "scores.npz")[old + "_" + panel]
            if old == "Z":
                assert d["network"] == meta["parent"]
                rows[0]["replay_maxabs"] = float(np.max(np.abs(data[:, 0, 0] - values)))
            row("C_archived", old, "archive", "official", values, np.nan, meta["bank"])
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(path, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "mechanism":
        mechanisms()
    else:
        with ProcessPoolExecutor(6) as pool:
            while True:
                pending = [
                    f
                    for f in (OUT / "banks").glob("*/*/*/*.json")
                    if not f.with_suffix(".csv").exists()
                ]
                list(pool.map(real, pending))
                if (
                    sys.argv[1] != "watch"
                    or len(list((OUT / "banks").glob("*/*/*/*.csv"))) >= 240
                ):
                    break
                time.sleep(24)
        pd.concat([pd.read_csv(f) for f in (OUT / "banks").glob("*/*/*/*.csv")]).to_csv(
            OUT / "real.csv", index=False
        )
