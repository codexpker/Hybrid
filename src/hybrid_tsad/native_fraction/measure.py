"""Sealed-bank evaluator. Threshold histograms reproduce the pinned VUS integral."""

import json
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .train import W, ROOT, digest, write
from ..local_evidence_metrics import truth, load_author_metric, AUTHOR
from ..left_smd_reliability_eval import independent_check


@lru_cache(3)
def labels(task):
    return truth(W, task)


@lru_cache(1)
def author():
    return load_author_metric(W / AUTHOR)


def volumes(y, s):
    metric = author()
    seq = metric.range_convers_new(y)
    ordered = np.sort(s)[::-1]
    thresholds = ordered[np.linspace(0, len(y) - 1, 250).astype(int)]
    first = np.searchsorted(-thresholds, -s, side="left")
    pred = np.bincount(first, minlength=250).cumsum()
    binary_tp = np.bincount(first, weights=y, minlength=250).cumsum()
    p = y.sum()
    pr, roc = [], []
    for window in range(101):
        ext = metric.sequencing(y, seq, window) - y
        tp_extra = np.bincount(first, weights=ext, minlength=250).cumsum()
        seg = metric.new_sequence(y, seq, window)
        hit = np.bincount(
            [first[a : b + 1].min() for a, b in seg], minlength=250
        ).cumsum() / len(seg)
        tp = binary_tp + tp_extra
        pn = p + tp_extra / 2
        tpr = np.minimum(tp / pn, 1) * hit
        fpr = (pred - tp) / (len(y) - pn)
        pr.append(np.diff(np.r_[0, tpr]) @ (tp / pred))
        t = np.r_[0, tpr, 1]
        roc.append(np.diff(np.r_[0, fpr, 1]) @ ((t[1:] + t[:-1]) / 2))
    return np.mean(pr), np.mean(roc)


def check():
    rng = np.random.default_rng(7001)
    errors = []
    for tied in (False, True):
        y = np.zeros(579, dtype=int)
        y[0:5] = y[223:240] = y[245:256] = y[-7:] = 1
        s = rng.normal(size=len(y))
        if tied:
            s = s.round()
        ours = volumes(y, s)
        ref = author().RangeAUC_volume_opt(y, s, 100, 250)
        errors.append(float(np.max(np.abs(np.asarray(ours) - [ref[-1], ref[-2]]))))
    assert max(errors) < 1e-10, errors
    write(
        ROOT / "metric_check.json",
        {"tied_untied_errors": errors, "author_sha": digest(W / AUTHOR)},
    )


def measure(file):
    meta = json.loads(file.read_text())
    dest = file.parent / "metrics.csv"
    if dest.exists():
        return
    bank = file.parent / "scores.npz"
    assert digest(bank) == meta["sha256"]
    yall = labels(meta["task"])
    rows = []
    with np.load(bank) as data:
        for key in data.files:
            panels = ["public"] if key in ("Z", "N_fresh", "N_source") else ["query"]
            if key == "Z" and "Z_query" not in data:
                panels.append("query")
            for panel in panels:
                a, b = meta["panels"][panel]
                s = data[key]
                if key == "Z" and panel == "query":
                    low = meta["panels"]["public"][0]
                    s = s[a - low : b - low]
                y = yall[a:b]
                assert len(s) == len(y) == b - a, (file, key, panel, len(s), len(y))
                if len(np.unique(y)) == 2:
                    ap = average_precision_score(y, s)
                    auc = roc_auc_score(y, s)
                    err = np.max(
                        np.abs(np.asarray(independent_check(y, s)) - [ap, auc])
                    )
                    assert err < 1e-10
                    vp, vr = volumes(y, s)
                else:
                    ap = auc = vp = vr = err = None
                mode = (
                    "random_F"
                    if meta["mode"] == "random_F"
                    else key.replace("Z_query", "Z")
                )
                rows.append(
                    dict(
                        task=meta["task"],
                        arm=meta["arm"],
                        seed=meta["seed"],
                        mode=mode,
                        panel=panel,
                        start=a,
                        stop=b,
                        positives=int(y.sum()),
                        AP=ap,
                        ROC_AUC=auc,
                        VUS_PR=vp,
                        VUS_ROC=vr,
                        check_error=err,
                        parent=meta["parent"],
                        bank=meta["sha256"],
                    )
                )
    pd.DataFrame(rows).to_csv(dest, index=False)


if __name__ == "__main__":
    check()
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(measure, sorted((ROOT / "banks").glob("*/*/bank.json"))))
