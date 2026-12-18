"""Post-seal attribution. Only aggregate event and window statistics are published."""

import time
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from ..conditional_response.campaign import wait
from ..lag_masked.data import digest, write
from .report import COMPARE, FOLDERS, ROOT, OUT, entries, save, read


def contributions(y, s):
    # Each tied group uses precision at its last rank, as in average_precision_score.
    idx = np.argsort(-s)
    last = np.searchsorted(-s[idx], -s, side="right") - 1
    a = y * y[idx].cumsum()[last] / (last + 1) / y.sum()
    np.testing.assert_allclose(a.sum(), average_precision_score(y, s), atol=1e-10)
    return a


def summarize(frame):
    n = len(frame)
    return dict(
        n=n,
        coverage=frame.out.mean(),
        zero=frame.zero.mean(),
        positive=frame.positive.mean(),
        both=(frame.zero & frame.positive).mean(),
        mean_score_F=frame.F.mean(),
        tf_change=frame.tf_change.mean(),
        tf_down=(frame.tf_change < -3e-6).mean(),
        tf_up=(frame.tf_change > 3e-6).mean(),
        response_change=frame.change.mean(),
        down=(frame.change < -3e-6).mean(),
        up=(frame.change > 3e-6).mean(),
        rank_F=frame.rank_F.mean(),
        rank_TF=frame.rank_TF.mean(),
        rank_ref=frame.rank_ref.mean(),
        rank_change=(frame.rank_F - frame.rank_ref).mean(),
    )


def analyze():
    stamp = read(OUT / "identity.json")
    from ..lag_masked.fusion_evaluate import RAW, events, labels

    metrics = pd.read_csv(FOLDERS["TF"] / "metrics.csv").set_index("task")
    row, cover, windows = [], [], []
    files = defaultdict(list)
    for task, _, panels, _ in entries("Z"):
        a, b = panels["public"]
        p = ROOT / "coverage" / (task + ".npy")
        assert digest(p) == stamp["coverage"][task]
        zero, pos, ok, due, k, w = np.load(p).astype(float).T
        cover.append(
            dict(
                task=task,
                n=b - a,
                zero=zero.mean(),
                positive=pos.mean(),
                available=np.maximum(zero, pos).mean(),
                edges=ok.sum(),
                due=due.sum(),
                used=k.sum(),
                dropped=(due - k).sum(),
                active_edge_scales=w.sum(),
            )
        )
        if task not in metrics.index:
            continue
        domain, file = metrics.loc[task, ["domain", "file"]]
        y = (
            pd.read_csv(RAW / file, sep=";").anomaly.to_numpy()
            if domain == "SKAB"
            else labels(task)
        )[a:b] > 0
        scores = {}
        for m, f in FOLDERS.items():
            path = f / "Z" / (task + ".npy")
            assert digest(path) == stamp["models"][m]["scores"][task]
            scores[m] = np.load(path).astype(float)
        ranks = {m: rankdata(s) / len(y) for m, s in scores.items()}
        ap = {m: contributions(y, s) for m, s in scores.items()}
        onset = np.zeros_like(y)
        diff = scores["F"] - scores["F-ref"]
        for i, j in events(y):
            q = slice(i, min(j, i + 32))
            onset[q] = True
            item = dict(
                domain=domain,
                file=file,
                task=task,
                start=a + i,
                end=a + j,
                length=j - i,
                response_score=diff[q].mean(),
                down=(diff[q] < -3e-6).mean(),
                up=(diff[q] > 3e-6).mean(),
                available=np.maximum(zero[q], pos[q]).mean(),
            )
            for m, r in ranks.items():
                item["on_" + m] = r[q].mean()
                item["whole_" + m] = r[i:j].mean()
                item["ap_" + m] = ap[m][i:j].sum()
            for x, t in COMPARE:
                for col in ("on_", "whole_", "ap_"):
                    item[col + x + "-" + t] = item[col + x] - item[col + t]
            row.append(item)
        part = pd.DataFrame(
            dict(
                task=task,
                point=np.arange(a, b),
                y=y,
                onset=onset,
                TF=scores["TF"],
                F=scores["F"],
                rank_TF=ranks["TF"],
                rank_F=ranks["F"],
                rank_ref=ranks["F-ref"],
                tf_change=scores["F"] - scores["TF"],
                change=diff,
                zero=zero > 0,
                positive=pos > 0,
                out=(zero + pos) > 0,
            )
        )
        files[domain, file].append(part)
    save("coverage", cover)
    e = pd.DataFrame(row)
    save("events", e)
    sub = e[~((e.domain == "SWAT") & (e.start == 722828))]
    assert len(sub[sub.domain == "PSM"]) == 71 and len(sub[sub.domain == "SWAT"]) == 34
    cols = [c for c in e if c.startswith(("on_", "whole_"))] + [
        "response_score",
        "down",
        "up",
        "available",
    ]
    save("event_mean", sub.groupby("domain", as_index=False)[cols].mean())
    save("event_units", e.groupby(["domain", "file"], as_index=False)[cols].mean())
    per = []
    pooled = defaultdict(list)
    for (domain, file), pieces in files.items():
        f = pd.concat(pieces, ignore_index=True)
        # Exactly ceil(5%) by original TF within the evaluation unit. Stable ties.
        normal = f[~f.y]
        tail = normal.nlargest(int(np.ceil(len(normal) * 0.05)), "TF")
        if file in ["machine-3-7", "machine-1-6", "machine-3-8"]:
            for _, z in tail.nlargest(3, "TF").iterrows():
                g = normal[(normal.point > z.point - 32) & (normal.point <= z.point)]
                windows.append(
                    dict(
                        file=file,
                        input_start=z.point - 191,
                        end_exclusive=z.point + 1,
                        normal_tail_start=g.point.min(),
                        **summarize(g),
                    )
                )
        for kind, g in [
            ("normal_top5", tail),
            ("onset", f[f.onset]),
            ("fault", f[f.y]),
            ("normal", normal),
        ]:
            pooled[domain, kind].append(g)
            for key, h in [("all", g), ("available", g[g.out]), ("none", g[~g.out])]:
                if len(h):
                    per.append(
                        dict(
                            domain=domain,
                            file=file,
                            phase=kind,
                            edge=key,
                            **summarize(h),
                        )
                    )
    save("normal_windows", windows)
    save("unit_attribution", per)
    strata = []
    for (domain, kind), parts in pooled.items():
        g = pd.concat(parts)
        for key, h in [
            ("all", g),
            ("available", g[g.out]),
            ("none", g[~g.out]),
            ("zero_only", g[g.zero & ~g.positive]),
            ("positive_only", g[g.positive & ~g.zero]),
            ("both", g[g.positive & g.zero]),
        ]:
            if len(h):
                strata.append(dict(domain=domain, phase=kind, edge=key, **summarize(h)))
    save("attribution_pooled", strata)
    df = pd.DataFrame(per)
    save(
        "attribution_macro",
        df.groupby(["domain", "phase", "edge"], as_index=False).mean(numeric_only=True),
    )


if __name__ == "__main__":
    wait(OUT / "report.json")
    start = time.monotonic()
    analyze()
    write(OUT / "event_cost.json", dict(seconds=time.monotonic() - start))
    print("done")
