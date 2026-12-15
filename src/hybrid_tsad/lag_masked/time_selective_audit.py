"""Reverse checks after training. Publish grouped quantities, never individual inputs."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .time_selective_collect import ROOT, TAB, COLUMNS

COMP = ["self_r", "cross_r", "view_r", "w"]
KEYS = ["domain", "seed", "task"]


def dist(x):
    return dict(
        n=len(x),
        unique=x.end.nunique(),
        **x[COLUMNS + ["G"]].mean().to_dict(),
        w05=x.w.quantile(0.05),
        w25=x.w.quantile(0.25),
        w50=x.w.median(),
        w75=x.w.quantile(0.75),
        w95=x.w.quantile(0.95),
        rmse=np.sqrt(x.joint2.mean()),
        win=(x.G > 0).mean(),
    )


def auc(x):
    y = x.contaminated
    if y.nunique() < 2:
        return {}
    return {c: roc_auc_score(y, -x[c]) for c in COMP}


def run(t=None):
    if t is None:
        t = pd.read_pickle(ROOT / "audit.pkl")
    groups = []
    pairs = []
    hist = []
    strata = []
    events = []
    post = []
    for keys, p in t[t.role == "adapt"].groupby(KEYS):
        unit = dict(zip(KEYS, keys))
        a = p.loc[p.index.repeat(p.exposures)].copy().reset_index(drop=True)
        n = a[~a.contaminated]
        assert len(n) > 0
        rows = {
            "all": a,
            "normal": n,
            "overlap": a[a.contaminated],
            "endpoint": a[a.event_endpoint],
            "unique_normal": p[~p.contaminated],
            "unique_overlap": p[p.contaminated],
        }
        for name in ("energy", "motion", "joint2"):
            lo, hi = n[name].quantile([0.25, 0.75])
            rows[name + "_low"] = n[n[name] <= lo]
            rows[name + "_mid"] = n[(n[name] > lo) & (n[name] < hi)]
            rows[name + "_high"] = n[n[name] >= hi]
        rows["overlap_hard"] = a[a.contaminated & (a.joint2 >= hi)]
        rows["overlap_easy"] = a[a.contaminated & (a.joint2 <= lo)]
        for name, x in rows.items():
            if len(x):
                groups.append(dict(**unit, group=name, **dist(x)))
                if name in (
                    "all",
                    "normal",
                    "overlap",
                    "joint2_high",
                    "overlap_hard",
                    "energy_high",
                ):
                    h, _ = np.histogram(x.w, np.linspace(0.2, 1, 17))
                    hist.extend(
                        dict(**unit, group=name, lower=0.2 + 0.05 * i, count=v)
                        for i, v in enumerate(h)
                    )
        for b, x in a[a.event_endpoint].groupby("event_start"):
            events.append(dict(**unit, start=int(b), **dist(x)))
        # Within-device comparisons, matched on the teacher's blind error quantiles.
        # Split the upper quartile further. Every stratified comparison requires both classes.
        cuts = n.joint2.quantile(np.arange(0.05, 1, 0.05))
        bins = np.searchsorted(cuts, a.joint2, side="right")
        out = []
        for i, x in a.groupby(bins):
            pair = int(x.contaminated.sum()) * int((~x.contaminated).sum())
            if pair:
                row = dict(
                    **unit,
                    bin=int(i),
                    nn=int((~x.contaminated).sum()),
                    na=int(x.contaminated.sum()),
                    count=pair,
                    **auc(x),
                )
                strata.append(row)
                out.append(row)
        for label, x in [("all", a), ("hard", a[a.joint2 >= hi])]:
            case = dict(
                **unit,
                subset=label,
                normal=int((~x.contaminated).sum()),
                overlap=int(x.contaminated.sum()),
            )
            z = x[~x.contaminated]
            for field in ["energy", "joint2", "motion", "G"]:
                case[field + "_rho"] = z[field].rank().corr(z.w.rank())
            case.update(auc(x))
            bins_ok = [v for v in out if label == "all" or v["bin"] >= 15]
            if bins_ok:
                case["matched_pairs"] = sum(v["count"] for v in bins_ok)
                case["matched_overlap"] = sum(v["na"] for v in bins_ok)
                for c in COMP:
                    case["matched_" + c] = (
                        sum(v["count"] * v[c] for v in bins_ok) / case["matched_pairs"]
                    )
            pairs.append(case)
    for seed, x in t[t.role == "post"].groupby("seed"):
        key = dict(seed=seed)
        n = x[~x.contaminated]
        rows = [("normal", -1, n), ("event", -1, x[x.event_endpoint])]
        rows.extend(
            ("episode", b, z) for b, z in x[x.event_endpoint].groupby("event_start")
        )
        for name, sub in [("clean", n), ("abnormal", x[x.event_endpoint])]:
            ci = np.searchsorted(n.w.quantile([0.25, 0.5, 0.75]), sub.w)
            rows.extend((name + "_q" + str(i + 1), -1, z) for i, z in sub.groupby(ci))
        for name, b, z in rows:
            y = z.filter(regex=r"^(S|U[0134])_").mean()
            post.append(dict(**key, group=name, start=b, **dist(z), **y.to_dict()))
    for name, values in [
        ("weight_groups", groups),
        ("weight_separation", pairs),
        ("weight_hist", hist),
        ("weight_error_bins", strata),
        ("adapt_events", events),
        ("PSM_post", post),
    ]:
        if not values:
            continue
        a = pd.DataFrame(values)
        a.to_csv(TAB / (name + ".csv"), index=False)
        print(name, len(a), flush=True)


if __name__ == "__main__":
    run()
