"""Offline summaries, file-macro for SKAB, device-macro for SMD."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

MET = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr", "event_rank"]
MAIN = "B1_H3_tail"
GROUP = ["permission", "panel", "stage", "domain"]


def write(df, p):
    df.to_csv(p, index=False)
    return df


def verify(path, df):
    old = pd.read_csv(path.parent / "guided_relation" / "real.csv")
    rows = []
    for method, arm, read, seed in [
        ("C", "C_archived", "official", 2025),
        ("C26", "C", "official", 2026),
        ("C27", "C", "official", 2027),
        ("B1", "B1", "official", 2025),
        ("B1_a2", "B1", "A2", 2025),
        ("B2", "B2", "official", 2025),
        ("B2_a2", "B2", "A2", 2025),
        ("abs", "C", "abs", 2025),
        ("C_a2", "C", "A2", 2025),
    ]:
        o = old[(old.arm == arm) & (old.read == read) & (old.seed == seed)].copy()
        o["permission"] = o.permission.replace({"archive": "source"})
        z = df[(df.method == method) & (df.domain != "SKAB")]
        j = o.merge(
            z,
            left_on=["task", "panel", "mode", "permission"],
            right_on=["task", "panel", "stage", "permission"],
            suffixes=("_old", ""),
            validate="one_to_one",
        )
        assert len(j) == len(o), (method, len(o), len(j))
        rows.append(
            dict(
                method=method,
                n=len(j),
                **{k: abs(j[k] - j[k + "_old"]).max() for k in MET[:4]},
            )
        )
    check = write(pd.DataFrame(rows), path / "replay.csv")
    assert check[MET[:4]].max().max() < 1e-9, check


def paired(contrasts):
    rows = []
    for keys, x in contrasts.groupby(GROUP + ["contrast"]):
        d = x.AP
        rows.append(
            dict(
                zip(GROUP + ["contrast"], keys),
                **x[MET].mean().to_dict(),
                n=len(d),
                median=d.median(),
                wins=(d > 0).sum(),
                ties=(d == 0).sum(),
                losses=(d < 0).sum(),
                top3=d.clip(lower=0).nlargest(3).sum() / d.clip(lower=0).sum()
                if d.max() > 0
                else np.nan,
            )
        )
    return pd.DataFrame(rows)


def main(path, complete=True):
    a = pd.read_csv(path / "metrics.csv.gz")
    if complete:
        verify(path, a)
    else:
        ready = a.groupby("task").stage.transform("nunique").eq(3)
        ready &= a.task.isin(a[a.stage == "Z"].task)
        a = a[ready | a.domain.eq("SKAB")]
    unit = a.groupby(GROUP + ["file", "method"])[MET].mean().reset_index()
    z = unit.groupby(GROUP + ["method"])[MET]
    domain = z.mean().reset_index()
    domain["n"] = z.size().to_numpy()
    write(domain, path / "domains.csv")
    pieces = []
    for keys, f in unit.groupby(GROUP):

        def diff(m, n, label):
            d = m.set_index("file")[MET] - n.set_index("file")[MET]
            assert not d.isna().any().any()
            pieces.append(
                d.reset_index().assign(**dict(zip(GROUP, keys)), contrast=label)
            )

        def by(name):
            return f[f.method == name]

        for name, x in f.groupby("method"):
            if name != "C":
                diff(x, by("C"), name + " - C")
            if name.endswith("_tail") and "_H" in name:
                prefix = name.split("_")[0]
                if prefix == "B1":
                    for other in ("Time", "OLS"):
                        name2 = name.replace("B1", other)
                        if len(by(name2)):
                            diff(x, by(name2), name + " - " + name2)
        if keys[2] == "U":
            u = unit[
                (unit.permission == keys[0])
                & (unit.panel == "query")
                & (unit.domain == keys[3])
            ]
            for name, x in f.groupby("method"):
                if name in ("B1", "B1_a2", "B1_tail"):
                    continue
                for prev in ("S", "Z"):
                    ref = u[(u.stage == prev) & (u.method == name)]
                    diff(x, ref, name + " U-" + prev)
                    if name != "C":
                        p = pieces[-1]
                        d = (
                            by("C").set_index("file")[MET]
                            - u[(u.stage == prev) & (u.method == "C")].set_index(
                                "file"
                            )[MET]
                        )
                        out = p.copy()
                        out[MET] = (p.set_index("file")[MET] - d).loc[p.file].to_numpy()
                        pieces.append(
                            out.assign(contrast=name + " vs C delta U-" + prev)
                        )
    pairs = write(pd.concat(pieces), path / "paired.csv")
    write(paired(pairs), path / "effects.csv")
    event = pd.read_csv(path / "events.csv.gz")
    ids = GROUP + ["task", "start", "end"]
    events = event.merge(
        event[event.method == "C"][ids + ["rank", "hit"]],
        on=ids,
        validate="many_to_one",
        suffixes=("", "_C"),
    )
    assert len(events) == len(event)
    events["gain"] = events["rank"] - events.rank_C
    events["hit_gain"] = events.hit - events.hit_C
    write(events, path / "event_changes.csv.gz")
    groups = GROUP + ["method", "duration"]
    h = (
        events.groupby(groups)
        .agg(
            events=("rank", "size"),
            length=("length", "median"),
            rank=("rank", "mean"),
            gain=("gain", "mean"),
            wins=("gain", lambda x: (x > 0).sum()),
            hit_gain=("hit_gain", "mean"),
        )
        .reset_index()
    )
    write(h, path / "duration.csv")
    cases = events[(events.panel == "public") & (events.permission == "source")].copy()
    index = ["domain", "task", "file", "start", "end", "length", "duration"]
    ca = cases.pivot(index=index, columns="method", values="rank").reset_index()
    ca["weak_C"] = ca.C <= ca.groupby("task").C.transform(lambda v: v.quantile(0.25))
    ca["weak_B1"] = ca.B1_a2 <= ca.groupby("task").B1_a2.transform(
        lambda v: v.quantile(0.25)
    )
    ca["relation_gain"] = ca.B1_a2 - ca.C
    ca["fusion_gain"] = ca[MAIN] - ca.C
    write(ca, path / "cases.csv")
    bins = []
    for dom, q in ca.groupby("domain"):
        for selection, x in [
            ("all", q),
            ("weak_C", q[q.weak_C]),
            ("weak_B1", q[q.weak_B1]),
            ("short", q[q.duration == "short"]),
            ("long", q[q.duration == "long"]),
        ]:
            if not len(x):
                continue
            bins.append(
                dict(
                    domain=dom,
                    subset=selection,
                    n=len(x),
                    relation_wins=(x.relation_gain > 0).sum(),
                    fusion_wins=(x.fusion_gain > 0).sum(),
                    delta=x.relation_gain.mean(),
                    delta_fused=x.fusion_gain.mean(),
                    length_rho=x.length.rank().corr(x.relation_gain.rank())
                    if x.length.nunique() > 1 and x.relation_gain.nunique() > 1
                    else np.nan,
                )
            )
    write(pd.DataFrame(bins), path / "rescues.csv")
    s = pd.read_csv(path / "overlap.csv.gz")
    z = s[(s.left == "C")].groupby(GROUP + ["right"])
    g = (
        z[["rho", "gain_right", "gain_left", "both", "either", "jaccard"]]
        .mean()
        .reset_index()
    )
    g["rho_n"] = z.rho.count().to_numpy()
    write(g, path / "complement.csv")
    v = pd.read_csv(path / "synthetic.csv")
    f = (
        v.groupby(["seed", "method", "bank", "edit"])[
            ["auc", "ap", "fpr", "tpr", "net", "tpr5", "gap", "gate"]
        ]
        .mean()
        .reset_index()
    )
    write(f, path / "seeds.csv")
    k = f.groupby(["method", "bank", "edit"])
    z = k.mean().drop(columns="seed").reset_index()
    z["sd"] = k.auc.std().to_numpy()
    write(z, path / "gaussian.csv")
    a = pd.read_csv(path / "history.csv")
    a["domain"] = a.task.where(~a.task.str.startswith("machine"), "SMD")
    z = (
        a.groupby(["domain", "method", "contrast"])
        .agg(
            n=("task", "size"),
            auc=("auc", "mean"),
            ap=("ap", "mean"),
            fpr=("fpr", "mean"),
            tpr=("tpr", "mean"),
            net=("net", "mean"),
            tpr5=("tpr5", "mean"),
        )
        .reset_index()
    )
    write(z, path / "background.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]), len(sys.argv) == 2)
