"""Join public labels after sealing all three versions; paired uncertainty."""

import time
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from ..conditional_local_events.score import merge
from ..conditional_local.evaluate import metrics, entries
from ..lag_masked.data import write, digest
from .mechanism_report import NBOOT, MODES, PAIRS, save, OUT, intervals
from .train import ROOT, P, CONFIG

FOLDERS = dict(P=P, T=ROOT / "T", TF=ROOT / "TF")
COLS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5"]


def seal():
    records = {}
    old = json.loads((P / "release/identity.json").read_text())["scores"]
    for m, path in FOLDERS.items():
        if m != "P":
            merge(folder=path, include_mechanisms=False)
        meta = json.loads((path / "Z.json").read_text())
        assert digest(path / "Z.pt") == meta["sha"]
        assert (
            meta["stream"] == CONFIG["stream"]
            and meta["signature"] == CONFIG["own_signature"]
        )
        scores = {f.stem: digest(f) for f in sorted((path / "Z").glob("*.npy"))}
        assert scores.keys() == old.keys() and len(scores) == 67
        if m == "P":
            assert scores == old and meta["sha"] == CONFIG["P_sha"]
        records[m] = dict(checkpoint=meta["sha"], scores=scores)
        (OUT / (m + ".json")).write_bytes((path / "Z.json").read_bytes())
    checks = json.loads((ROOT / "checks.json").read_text())
    write(OUT / "checks.json", checks)
    write(OUT / "replay.json", json.loads((ROOT / "replay.json").read_text()))
    write(OUT / "identity.json", records)


def block_ap(y, s, w):
    # Sort once; all positives tied at the same score share its final precision.
    order = np.argsort(-s)
    block = order // 1024
    pos = np.flatnonzero(y[order])
    last = np.searchsorted(-s[order], -s[order[pos]], side="right") - 1

    def estimate(count):
        weight = count[block]
        den = weight.cumsum()[last]
        positive = (weight * y[order]).cumsum()[last]
        num = weight[pos]
        return (
            ((positive / den.clip(min=1)) * num).sum() / num.sum()
            if num.sum()
            else np.nan
        )

    np.testing.assert_allclose(
        estimate(np.ones(w.shape[1])), average_precision_score(y, s), atol=1e-10
    )
    return np.array([estimate(row) for row in w])


def public(*, folders=FOLDERS, pairs=PAIRS, save=save, reuse=("P",)):
    modes = tuple(folders)
    from ..lag_masked.fusion_evaluate import labels, events

    all_scores = []
    for m, path in folders.items():
        if m not in reuse:
            metrics(path, seed=CONFIG["seed"])
        f = pd.read_csv(path / "metrics.csv")
        assert (
            f.panel.eq("public").all()
            and len(f) == 64
            and np.isfinite(f[COLS]).all().all()
        )
        all_scores.append(f.assign(model=m))
    f = pd.concat(all_scores)
    assert f.groupby(["task", "points", "positives"]).size().eq(len(modes)).all()
    units = f.groupby(["domain", "file", "model"])[COLS].mean()
    save("unit_metrics", units.reset_index())
    tab = units.AP.unstack("model")[list(modes)]
    for a, b in pairs:
        tab[a + "-" + b] = tab[a] - tab[b]
    save("units", tab.reset_index())
    ap = tab.groupby("domain").mean()
    save("public_ap", ap.reset_index())
    save("metrics", units.groupby(["domain", "model"]).mean().reset_index())
    print(ap)
    paired = []
    swat = []
    rng = np.random.default_rng(121802)
    for domain in ["SMD", "SKAB", "PSM", "SWAT"]:
        device = domain in ("SMD", "SKAB")
        if device:
            table = tab.loc[domain]
            n = len(table)
            assert n == (28 if domain == "SMD" else 33)
            samples = rng.integers(n, size=(NBOOT, n))
            draws = {m: table[m].values[samples].mean(1) for m in modes}
        else:
            a, b = next(p["public"] for task, _, p, _ in entries("Z") if task == domain)
            y = labels(domain)[a:b] > 0
            n = (b - a + 1023) // 1024
            w = rng.multinomial(n, np.ones(n) / n, size=NBOOT)
            draws = {}
            for m, path in folders.items():
                s = np.load(path / "Z" / (domain + ".npy"))
                assert len(s) == len(y)
                np.testing.assert_allclose(
                    average_precision_score(y, s), ap.loc[domain, m], atol=1e-9
                )
                draws[m] = block_ap(y, s, w)
                if domain == "SWAT":
                    i, j = max(events(y), key=lambda r: r[1] - r[0])
                    assert (i + a, j + a) == (722828, 758728) and not y[
                        j : j + 192
                    ].any()
                    keep = np.ones(len(s), bool)
                    keep[i:j] = False
                    r = rankdata(s) / len(s)
                    swat.append(
                        dict(
                            model=m,
                            AP=ap.loc[domain, m],
                            AP_without=average_precision_score(y[keep], s[keep]),
                            whole=r[i:j].mean(),
                            onset=r[i : i + 32].mean(),
                            sustained=r[i + 32 : j].mean(),
                            prefix=r[i + 32 : i + 191].mean(),
                            full=r[i + 191 : j].mean(),
                            recovery=r[j : j + 192].mean(),
                        )
                    )
        for a, b in pairs:
            key = a + "-" + b
            delta = draws[a] - draws[b]
            lo, hi = intervals(delta[np.isfinite(delta)])
            row = dict(
                domain=domain,
                comparison=key,
                delta=ap.loc[domain, key],
                lo=lo,
                hi=hi,
                units=n,
                draws=np.isfinite(delta).sum(),
            )
            if device:
                u = table[key]
                row.update(
                    wins=(u > 0).sum(),
                    ties=(u == 0).sum(),
                    losses=(u < 0).sum(),
                    median=u.median(),
                    large_loss=(u <= -0.05).sum(),
                )
            paired.append(row)
    save("paired_ap", paired)
    save("swat", swat)


def costs():
    rows = []
    for m in MODES:
        for job in ["mechanism", "holdout"] + (
            [] if m == "P" else ["Z"] + [f"lane{i}/done" for i in range(4)]
        ):
            meta = json.loads((ROOT / m / (job + ".json")).read_text())
            rows.append(
                dict(
                    mode=m,
                    job=job,
                    seconds=meta["seconds"],
                    peak_bytes=meta["peak_bytes"],
                )
            )
    save("cost", rows)


if __name__ == "__main__":
    start = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    seal()
    public()
    costs()
    print("analysis seconds", time.monotonic() - start)
