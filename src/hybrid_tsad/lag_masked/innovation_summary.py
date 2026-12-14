"""CPU only. Compute within-task paired differences before macro reduction."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

M = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr", "event_rank"]
K = ["domain", "panel", "stage", "read"]


def save(path, name, data):
    data.to_csv(path / (name + ".csv"), index=False)
    return data


def summarize(path):
    data = pd.read_csv(path / "metrics.csv.gz")
    assert data.AP_ROC_check.abs().max() < 1e-8
    unit = data.groupby(K + ["file", "method"])[M].mean().reset_index()
    g = unit.groupby(K + ["method"])
    save(path, "absolute", g[M].mean().assign(n=g.size()).reset_index())

    def contrasts(s):
        z = s.xs("Z", level="stage")
        result = {}
        for a, b in [
            ("D", "B"),
            ("D", "C"),
            ("B", "A"),
            ("C", "A"),
            ("D", "A"),
            ("D", "original"),
            ("D", "B1"),
            ("D", "OLS"),
        ]:
            result[a + "-" + b] = z[a] - z[b]
        result["interaction"] = z.D - z.B - z.C + z.A
        return pd.concat(result, names=["contrast"]).dropna().reset_index()

    p = unit.pivot(index=K + ["file"], columns="method", values=M)
    diffs = pd.concat(
        [
            contrasts(p[k])
            .rename(columns={0: k})
            .set_index(["contrast", "domain", "panel", "read", "file"])[k]
            for k in M
        ],
        axis=1,
    ).reset_index()
    save(path, "paired", diffs)
    save(path, "dispersion", distribution(diffs, "AP"))
    query = unit[(unit.domain == "PSM") & (unit.panel == "query")]
    parts = []
    for readout in ("official", "abs", "A2"):
        pairs = {}
        for name in ("D", "original"):
            x = query[(query.method == name) & (query.read == readout)].set_index(
                "stage"
            )[M]
            if set(x.index) == {"Z", "S", "U"}:
                for high, low in ("US", "UZ", "SZ"):
                    pairs[name + "_" + high + "-" + low] = x.loc[high] - x.loc[low]
        if readout == "official":
            assert len(pairs) == 6
            pairs["interaction_US"] = pairs["D_U-S"] - pairs["original_U-S"]
            for stage in ("Z", "S", "U"):
                both = query[
                    (query.read == readout) & (query.stage == stage)
                ].set_index("method")[M]
                pairs["D-original_" + stage] = both.loc["D"] - both.loc["original"]
        parts.append(
            pd.DataFrame(pairs)
            .T.rename_axis("contrast")
            .reset_index()
            .assign(read=readout)
        )
    save(path, "transfer", pd.concat(parts))
    events = pd.read_csv(path / "events.csv.gz")
    psm = events.query(
        "domain=='PSM' and panel=='query' and read=='official' and method in ['original','D']"
    ).pivot(
        index=["method", "start", "end", "duration"], columns="stage", values="rank"
    )
    save(
        path, "psm_events", psm.assign(us=psm.U - psm.S, uz=psm.U - psm.Z).reset_index()
    )
    e = events.pivot(
        index=K + ["file", "task", "start", "end", "duration"],
        columns="method",
        values="rank",
    )
    ep = contrasts(e).rename(columns={0: "delta"})
    ep.to_csv(path / "event_pairs.csv.gz", index=False)
    save(path, "event_spread", distribution(ep, "delta"))
    normal = pd.read_csv(path / "normal.csv")
    normal.loc[normal.task.str.startswith("machine"), "task"] = "SMD"
    save(
        path,
        "normal_macro",
        normal.groupby(["task", "cell", "mode"]).mean(numeric_only=True).reset_index(),
    )
    banks = pd.read_csv(path / "banks.csv")
    banks["domain"] = banks.task.where(
        ~banks.task.str.startswith("machine"), "SMD"
    ).where(~banks.task.str.startswith("sk_"), "SKAB")
    cost = (
        banks.assign(n=banks.stop - banks.start)
        .groupby(["cell", "stage", "domain"])[["seconds", "n", "wall"]]
        .sum()
    )
    save(path, "cost", cost.assign(rate=cost.n / cost.seconds).reset_index())
    for k in ("weak", "timing", "prediction", "paths", "grid"):
        f = pd.read_csv(path / (k + ".csv"))
        keys = {
            "weak": ["arm", "read", "level", "bank", "sign"],
            "timing": ["arm", "read", "level"],
            "prediction": ["arm"],
            "paths": ["arm", "path"],
            "grid": ["arm", "read", "level", "mult", "length"],
        }[k]
        save(
            path,
            k + "_macro",
            f.drop(
                columns=["seed", "lag", "noise"] + (["bank"] if k == "timing" else []),
                errors="ignore",
            )
            .groupby(keys)
            .mean(numeric_only=True)
            .reset_index(),
        )


def distribution(frame, column):
    rows = []
    keys = ["contrast", "domain", "panel", "read"]
    for key, x in frame.groupby(keys):
        a = x[column]
        b = a.clip(lower=0)
        rows.append(
            dict(
                zip(keys, key),
                mean=a.mean(),
                median=a.median(),
                n=len(a),
                wins=sum(a > 0),
                losses=sum(a < 0),
                ties=sum(a == 0),
                top3=b.nlargest(3).sum() / b.sum() if b.sum() else np.nan,
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
