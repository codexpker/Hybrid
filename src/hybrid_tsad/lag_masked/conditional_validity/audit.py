"""Verification tables for the frozen decomposition, precision contributions and calibration."""

import numpy as np
import pandas as pd

from .aggregate import load, shards
from .common import (
    COMP,
    LAYER,
    OLD,
    OUT,
    SEEDS,
    bank,
    cfg,
    close,
    digest,
    entries,
    factors,
    index,
    table,
    tasks,
)
from .statistics import intervals


def endpoint():
    df = shards("endpoint")
    assert len(df) == len(load("device_auc_interval"))
    a = (
        load("device_seed")
        .query("score=='end'")
        .groupby(["task", "panel", "width"])
        .gap.mean()
    )
    b = (
        df.query("term=='end_gap'")
        .set_index(["task", "panel", "width"])
        .value.sort_index()
    )
    assert a.index.equals(b.index)
    close(a, b, 2e-5)
    table("endpoint_units", df.sort_values(["task", "panel", "width", "term"]))
    summary = []
    for key, sub in df.groupby(["domain", "panel", "width"]):
        domain, panel, width = key
        values = []
        for task, z in sub.groupby("task"):
            assert digest(LAYER / f"anchor_{task}.npz") == z.anchor_sha.iloc[0]
            with np.load(OUT / "anchors" / f"{task}_{panel}_{width}.npz") as archive:
                order = list(z.term)
                close(z.value, archive["point"])
                values.append(np.vstack([archive["point"], archive["draws"]]))
        av = np.mean(values, 0)
        close(av[:, 0], av[:, 1] + av[:, 2], 1e-10)
        close(av[:, 2], av[:, 3] - av[:, 4], 1e-10)
        for j, term in enumerate(order):
            lo, hi = intervals(av[1:, j])
            x = np.asarray(values)[:, 0, j]
            summary.append(
                dict(
                    domain=domain,
                    panel=panel,
                    width=width,
                    devices=len(values),
                    term=term,
                    mean=av[0, j],
                    lo=lo,
                    hi=hi,
                    positive=(x > 0).sum(),
                    median=np.median(x),
                )
            )
    table("endpoint", summary)


def source():
    rows = []
    hv = np.load(LAYER / "HAI.npz")["u"][:, 0]
    for seed in SEEDS:
        q, k, w = factors(seed)
        fit = np.concatenate([bank(f"fit{seed}_{j}")[:256, 0] for j in range(2)])
        for desc, raw in [("HAI_cal", hv), ("source512", fit)]:
            for j, name in enumerate([*COMP, "R0", "Relation"]):
                x = raw / q
                vals = raw[:, j] if j < 4 else (x.mean(1) if name == "R0" else x @ w)
                q1, med, q3, p95, p99 = np.quantile(
                    vals, [0.25, 0.50, 0.75, 0.95, 0.99]
                )
                if desc == "HAI_cal" and name == "Relation":
                    close(np.sort(vals)[485], cfg(seed)["thresholds"]["relation"])
                rows.append(
                    dict(
                        seed=seed,
                        group=desc,
                        score=name,
                        n=len(vals),
                        median=med,
                        iqr=q3 - q1,
                        q95=p95,
                        q99=p99,
                        scaled_iqr=k * (q3 - q1) if j >= 4 else None,
                        scaled_q99=k * p99 if j >= 4 else None,
                    )
                )
    table("source_scale", rows)


def verify_legacy():
    metrics = pd.read_csv(OLD / "metrics.csv", float_precision="round_trip")
    events = pd.read_csv(OLD / "events.csv")
    checks = (
        load("event_support")
        .query("width==0.5")
        .sort_values(["task", "panel", "start"])
    )
    original = events[
        events.task.isin(tasks()) & events.method.eq("Time") & events.seed.eq(2025)
    ]
    original = original.sort_values(["task", "panel", "start"])
    assert len(checks) == len(original)
    for left, right in [("start", "start"), ("stop", "end")]:
        close(checks[left], original[right], 0.0)
    # Reuse per-file weights from the original evaluation; only public/QUERY score identity is checked.
    rows = []
    for key, f in metrics.groupby(["domain", "panel", "seed"]):
        if key[1] != "query":
            continue
        m = f.groupby("method")[["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5"]].mean()
        d = m.loc["E-U"] - m.loc["E-S"]
        assert abs(d.AP) < 4e-9
        rows.append(dict(domain=key[0], panel=key[1], seed=key[2], **d.to_dict()))
    table("readout_adaptation", rows)
    identity = load("distribution")
    assert identity.loc[identity.score.eq("Time")].shape[0] == 174
    assert identity.score_identity_error.max() < 1e-9
    # Only index banks actually consumed, without paths or disclosive raw values.
    seen = ["PSM_adapt", "SMD_adapt"] + [f"fit{s}_{j}" for s in SEEDS for j in range(2)]
    for t in tasks():
        seen += [r["file"] for r in entries(t)]
        seen += [f"score_{p}_{t}_{s}" for p in ("public", "query") for s in SEEDS]
    assert len(seen) == len(set(seen))
    rows = []
    for name in sorted(seen):
        b = index()[name]
        rows.append(
            dict(
                file=name,
                start=b["start"],
                stop=b["stop"],
                sha=b["sha"],
                model=b.get("model"),
            )
        )
    table("reused", rows)


def devices():
    d = load("device_seed")
    full = load("distribution")
    support = load("coverage")
    f = load("endpoint_units")
    a = load("device_interval")
    rows = []
    for r in support[support.task != "PSM"].itertuples():

        def mask(x, axis=True):
            keep = (x.task == r.task) & (x.panel == r.panel)
            return x[keep & (x.width == r.width)] if axis else x[keep]

        ap = mask(full, False).groupby("score").AP.mean()
        row = dict(
            task=r.task,
            panel=r.panel,
            width=r.width,
            events=r.n_events,
            supported=r.n_supported,
            cases=r.n_cases,
            pairs=r.n_pairs,
            blocks=r.n_blocks,
            Time_AP=ap.Time,
            Uniform_AP=ap.Uniform,
            combined_AP=ap["E-S"],
            delta_AP=ap["E-S"] - ap.Time,
        )
        if r.n_supported:
            win = mask(d).groupby("score").win.mean()
            terms = mask(f).set_index("term")
            ci = mask(a).set_index("term")
            row.update(
                end_win=win.end,
                diff_win=win["diff"],
                r0_win=win.R0,
                r_win=win.Relation,
                Time_win=win.Time,
                Uniform_win=win.Uniform,
                combined_win=win["E-S"],
                delta_win=win["E-S"] - win.Time,
                delta_lo=ci.loc["delta:E-S vs Time", "lo"],
                delta_hi=ci.loc["delta:E-S vs Time", "hi"],
                peer_term=terms.loc["peer_term", "value"],
            )
        rows.append(row)
    table("SMD", rows)


def run():
    endpoint()
    source()
    verify_legacy()
    devices()
    print("Verified conditional identities, events, archive and attribution.")


if __name__ == "__main__":
    run()
