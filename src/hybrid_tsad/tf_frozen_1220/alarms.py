"""After sealing only. Preserve the original event clock, including truncated starts."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from .freeze import p, D, real, MODELS, ALL
from .paired import merge, save, summary, MAIN

KEY = ["domain", "file", "record", "model"]
SCORES = "AP ROC_AUC fpr5 tpr_at".split()
ALARM = "fpr tpr deviation fp1000 onset_tpr onset_event event_hit recovery_fpr recovery_event".split()
COUNTS = "points positives events recovery_n".split()
COLS = SCORES + COUNTS + ALARM + ["threshold"]


def alarm(y, s, cut):
    hit = s > cut
    onset = np.zeros_like(y)
    recovery = onset.copy()
    on, anyhit, after = [], [], []
    for i, j in real.events(y):
        m = min(i + 32, j)
        onset[i:m] = True
        on.append(hit[i:m].any())
        anyhit.append(hit[i:j].any())
        z = j
        while z < min(j + 192, len(y)) and not y[z]:
            z += 1
        recovery[j:z] = True
        if z > j:
            after.append(hit[j:z].mean())
    fpr = hit[~y].mean()
    return dict(
        threshold=cut,
        points=len(y),
        positives=y.sum(),
        events=len(on),
        recovery_n=recovery.sum(),
        fpr=fpr,
        tpr=hit[y].mean(),
        deviation=abs(fpr - 0.05),
        fp1000=1000 * fpr,
        onset_tpr=hit[onset].mean(),
        onset_event=np.mean(on),
        event_hit=np.mean(anyhit),
        recovery_fpr=hit[recovery].mean() if after else np.nan,
        recovery_event=np.mean(after) if after else np.nan,
    )


def rank(y, s):
    return dict(
        AP=average_precision_score(y, s),
        ROC_AUC=roc_auc_score(y, s),
        **real.rates(s[~y], s[y], None),
    )


def check(raw, mode):
    h = pd.read_csv(p.OUT / "segment.csv.gz", float_precision="round_trip")
    h = h[(h.panel == mode) & h.model.isin(MODELS if mode == "public" else MODELS[:2])]
    g = raw[raw.seed.isin(["2025", "2026", "2027"])].copy()
    g["seed"] = g.seed.astype(int)
    g = g.rename(columns={"record": "task", "fpr": "source_fpr", "tpr": "source_tpr"})
    z = h.merge(g, on=["seed", "model", "domain", "file", "task"], validate="1:1")
    assert len(h) == len(z) == len(g)
    errs = {
        key: abs(z[key + "_x"] - z[key + "_y"]).max()
        for key in SCORES + ["source_fpr", "source_tpr"]
    }
    e = pd.read_csv(p.OUT / "events.csv.gz", float_precision="round_trip")
    e = (
        e[(e.panel == mode) & e.model.isin(h.model.unique())]
        .groupby(["seed", "model", "task"], as_index=False)
        .recovery_fpr.mean()
    )
    z = e.merge(g, on=["seed", "model", "task"], validate="1:1")
    assert len(z) == len(g)
    np.testing.assert_allclose(z.recovery_fpr_x, z.recovery_event, atol=1e-14)
    errs["recovery_event"] = abs(z.recovery_fpr_x - z.recovery_event).max()
    assert max(errs.values()) < 1e-12, errs
    return dict(n=len(z), **errs)


def evaluate(a):
    cuts = p.read(D / "cuts.json")["cuts"]
    w = np.load(D / "weak.npz")
    pub, que = [], []
    clean = {}
    for mode in ["public", "query"]:
        for t, r in real.axis(2025, mode).items():
            lo, hi = r["lo"], r["hi"]
            d = real.domain(t)
            f = r["file"]
            truth = (
                pd.read_csv(
                    real.RAW / f, sep=";", usecols=["anomaly"]
                ).anomaly.to_numpy()
                if d == "SKAB"
                else np.asarray(real.labels(t))
            ) > 0
            y = truth[lo:hi]
            assert len(y) == hi - lo
            if mode == "public":
                ends = a["m" + t][:, 0].astype(int)
                c = np.r_[0, truth.cumsum()]
                clean[t] = c[ends + 1] == c[ends - 191]
            if y.min() == y.max():
                assert d == "SKAB"
                continue
            for k in p.SEEDS:
                rr = real.axis(k, mode)[t]
                assert (rr["lo"], rr["hi"], rr["file"]) == (lo, hi, f)
                models = MODELS if mode == "public" else MODELS[:2]
                data = dict(zip(models, real.get_scores(rr, models).T))
                if k == 2025 and mode == "public":
                    data.update(dict(zip(ALL[:2], w[t].astype(float).T)))
                for model, s in data.items():
                    key = dict(
                        seed=str(k) if model in MODELS else "shared",
                        domain=d,
                        file=f,
                        record=t,
                        model=model,
                    )
                    score = rank(y, s)
                    base = alarm(y, s, cuts[str(k)]["source"][model])
                    if mode == "public":
                        pub.append(dict(**key, **score, **base))
                        continue
                    tail = np.sort(s[~y])
                    limits = dict(
                        source=base["threshold"],
                        past=cuts[str(k)]["target"][t][model],
                        empirical=tail[-1 - len(tail) // 20],
                    )
                    for rule, q in limits.items():
                        z = alarm(y, s, q)
                        if rule == "past":
                            assert rank(y, s.copy()) == score
                        if rule == "empirical":
                            assert (z["tpr"], z["fpr"]) == (
                                score["tpr_at"],
                                score["fpr5"],
                            )
                        que.append(dict(**key, **score, rule=rule, **z))
    b = save("B_public_records", merge(pd.DataFrame(pub), KEY, COLS))
    files = save(
        "B_public_files", summary(b, ["domain", "file", "seed", "model"], COLS)
    )
    save("B_public", summary(files, ["domain", "seed", "model"], COLS))
    c = save("C_records", merge(pd.DataFrame(que), KEY + ["rule"], COLS))
    domain = save("C_query", summary(c, ["domain", "model", "seed", "rule"], COLS))
    for x, keys, name in [
        (c, KEY + ["seed"], "C_device_delta"),
        (domain, ["domain", "model", "seed"], "C_domain_delta"),
    ]:
        by = x.set_index(keys + ["rule"])[SCORES + ALARM + ["threshold"]]
        change = by.xs("past", level="rule") - by.xs("source", level="rule")
        assert (change[SCORES] == 0).all().all()
        delta = save(name, change.reset_index())
        if x is c:
            smd = delta[(delta.domain == "SMD") & (delta.seed == MAIN)]
            save(
                "C_device_counts",
                [
                    dict(
                        model=m,
                        metric=var,
                        n=len(v),
                        up=(v[var] > 0).sum(),
                        down=(v[var] < 0).sum(),
                        equal=(v[var] == 0).sum(),
                        median=v[var].median(),
                        minimum=v[var].min(),
                        maximum=v[var].max(),
                    )
                    for m, v in smd.groupby("model")
                    for var in ALARM
                ],
            )
    return clean, dict(
        public=check(b, "public"), query=check(c[c.rule == "source"], "query")
    )
