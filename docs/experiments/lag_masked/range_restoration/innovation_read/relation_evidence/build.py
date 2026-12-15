"""Offline tables and report. Read only the current result CSVs and frozen aggregates."""

from pathlib import Path
import json
import pandas as pd
import numpy as np
import mistune

P = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(P / name)


def save(df, name):
    df.to_csv(P / (name + ".csv"), index=False)
    return df


def collect(name):
    return pd.concat([read(f"{name}{s}.csv") for s in (2025, 2026, 2027)])


def avg(df, k, m):
    return df.groupby(k, as_index=False)[m].mean()


def summary(df, k, m):
    tab = df.groupby(k)[m].agg(["mean", "std", "min", "max"])
    tab.columns = ["_".join(c) for c in tab.columns]
    return tab.reset_index()


def paired(df, key, contrasts, m):
    rows = []
    for a, b in contrasts:
        x, y = [df[df.method == t].set_index(key)[m] for t in (a, b)]
        assert (
            x.index.is_unique
            and y.index.is_unique
            and x.index.sort_values().equals(y.index.sort_values())
        )
        rows.append((x - y).reset_index().assign(method=a + " − " + b))
    return pd.concat(rows, ignore_index=True)


def tab(df, n=5):
    return (
        '<div class="flow">'
        + df.to_html(
            index=False, border=0, float_format=lambda v: f"{v:.{n}f}", na_rep="—"
        )
        + "</div>"
    )


full = read("metrics.csv")
m = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5"]
k = ["domain", "seed", "file"]
assert len(full) == 1290 and full.AP_ROC_check.max() < 1e-10
public = avg(full.query("panel=='public'"), k + ["method"], m)
old = (
    read("../generic_structure/units.csv")
    .query("stage=='G'")
    .rename(columns={"mode": "method"})
)
allq = read("../time_selective/all_tasks.csv")
query = full.query("panel=='query'").copy()
assert len(query) == 29 * 3 * 6
for df, prior, idcols in [
    (public, old.query("method=='Time'"), k),
    (query, allq.query("stage=='S'"), ["domain", "seed", "task"]),
]:
    a, b = [
        v.set_index(idcols)[m].sort_index() for v in [df.query("method=='Time'"), prior]
    ]
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
public = save(
    pd.concat([public, old.query("method!='Time'")[public.columns]]), "public_units"
)
query = save(
    pd.concat(
        [
            query,
            allq.rename(columns={"stage": "method"}).assign(
                file=allq.task, panel="query"
            )[
                query.columns.intersection(
                    allq.columns.union(["method", "panel", "file"])
                )
            ],
        ]
    ),
    "query_units",
)
effects = []
panels = []
for panel, df, contrasts in [
    (
        "public",
        public,
        [
            ("E-S", "Time"),
            ("E-S", "Uniform"),
            ("Time", "Own"),
            ("FrFT", "Time"),
            ("E-S", "Own"),
            ("E-S", "FrFT"),
        ],
    ),
    (
        "query",
        query,
        [
            ("E-S", "Time"),
            ("E-U", "E-S"),
            ("E-U", "E-Z"),
            ("E-U", "Time"),
            ("E-U", "U0"),
            ("U0", "S"),
        ],
    ),
]:
    z = avg(df, ["domain", "method", "seed"], m).assign(panel=panel)
    panels.append(z)
    effects.append(paired(df, k, contrasts, m).assign(panel=panel))
per = save(pd.concat(panels), "by_seed")
main = save(summary(per, ["domain", "panel", "method"], m), "main")
delta = save(pd.concat(effects), "unit_pairs")
paired_seeds = save(
    avg(delta, ["panel", "domain", "method", "seed"], m), "paired_seeds"
)
save(summary(paired_seeds, ["panel", "domain", "method"], m), "paired")
device = save(
    avg(
        delta.query("domain in ['SMD','SKAB']"),
        ["domain", "panel", "method", "file"],
        m,
    ),
    "device_means",
)
stats = []
for key, v in device.groupby(["domain", "panel", "method"]):
    pos = v.AP.clip(lower=0)
    stats.append(
        dict(
            domain=key[0],
            panel=key[1],
            contrast=key[2],
            median=v.AP.median(),
            positive=(v.AP > 0).sum(),
            negative=(v.AP < 0).sum(),
            tied=(v.AP == 0).sum(),
            top3_share=pos.nlargest(3).sum() / pos.sum() if pos.sum() else np.nan,
        )
    )
save(pd.DataFrame(stats), "spread")
events = read("events.csv").query("panel=='query' and task=='PSM'")
e = save(
    events.pivot(
        index=["seed", "start", "end", "length"], columns="method", values="rank"
    ).reset_index(),
    "PSM",
)
assert len(e) == 150
s = collect("syn")
h = ["auc", "ap", "fpr", "tpr", "tpr5", "gap"]
result = save(avg(s, ["seed", "experiment", "method", "level"], h), "controlled_seed")
save(summary(result, ["experiment", "method", "level"], h), "controlled")
save(
    paired(
        s,
        ["seed", "experiment", "level", "lag", "noise", "bank"],
        [("E-S", "Time"), ("E-S", "Uniform"), ("Uniform", "Time")],
        h,
    ),
    "controlled_pairs",
)
perf = avg(per, ["domain", "panel", "method"], m)
perf["domain"] = perf.domain.replace({"SWAT": "SWaT"})
syn = avg(result, ["experiment", "method", "level"], h)
group = (
    avg(
        s.query("experiment=='timing' and level=='system'"),
        ["noise", "lag", "method"],
        ["auc"],
    )
    .pivot(index=["noise", "lag"], columns="method", values="auc")
    .reset_index()
)
risk = avg(
    full.query("panel=='query'"), ["domain", "method"], ["fpr", "tpr", "event_rank"]
)
resp = avg(
    read("response.csv").query("stage=='S'"),
    ["domain"],
    ["own", "joint", "proxy_auc", "paired_win", "variation_share"],
)
diag = avg(collect("prediction"), ["method", "driver"], ["rmse", "slope"])
src = read("../generic_structure/normal_summary.csv").query("stage=='G'")[
    ["mode", "domain", "mse_mean"]
]
cost = read("runtime.csv")[["task", "model", "channels", "ms_per_window", "peak_MiB"]]
links = [
    "main",
    "by_seed",
    "paired",
    "paired_seeds",
    "public_units",
    "query_units",
    "unit_pairs",
    "spread",
    "device_means",
    "metrics",
    "events",
    "PSM",
    "controlled",
    "controlled_seed",
    "controlled_pairs",
    "response",
    "runtime",
]
files = " ".join(f'<a href="{v}.csv">{v}</a>' for v in links)
view = collect("views")
view["group"] = np.where(view.cell.isin(["EE", "LL"]), "coordinated", "shifted")
counts = view.query("stage=='S'")[
    ["all_true", "legal_true", "stat_correct", "neural_correct"]
].sum()
print(counts)
for v in ["stat_exact", "neural_exact", "joint_gain", "stat_lag", "neural_lag"]:
    assert (
        view.groupby(["seed", "lag", "noise", "bank", "cell"])[v].nunique() == 1
    ).all()
viewtab = save(
    avg(
        view,
        ["stage", "group"],
        [
            "stat_view_agree",
            "neural_view_agree",
            "view_rank_sd",
            "joint_gain",
            "local_relation",
            "system_relation",
            "system",
            "time",
        ],
    ),
    "view_summary",
)
es = (
    read("events.csv")
    .pivot(
        index=["panel", "domain", "task", "start", "length", "seed"],
        columns="method",
        values="rank",
    )
    .reset_index()
)
es["shift"] = es["E-S"] - es.Time
ev = save(
    es.groupby(["panel", "domain", "task", "start", "length"])["shift"]
    .agg(["mean", "min", "max"])
    .reset_index(),
    "event_changes",
)
rows = []
for (panel, d), v in ev.groupby(["panel", "domain"]):
    rows.append(
        dict(
            panel=panel,
            domain=d,
            events=len(v),
            rise=(v["mean"] > 0).sum(),
            rise_all=(v["min"] > 0).sum(),
            fall_all=(v["max"] < 0).sum(),
            equal_weight=v["mean"].mean(),
            duration_weight=np.average(v["mean"], weights=v.length),
        )
    )
eventtab = save(pd.DataFrame(rows), "event_summary")
c = read("coord.csv").query("group=='cochange' and method in ['E-S','Time']")
ctab = save(
    avg(
        avg(c, ["panel", "domain", "method", "file", "seed"], ["rank", "top5", "fpr"]),
        ["panel", "domain", "method"],
        ["rank", "top5", "fpr"],
    ),
    "coord_summary",
)
shift = avg(read("drift.csv"), ["domain", "group"], ["mean_abs", "rank_abs"])
files += " ".join(
    f'<a href="{name}.csv">{name}</a>'
    for name in [
        "event_changes",
        "event_summary",
        "coord",
        "coord_summary",
        "drift",
        "view_summary",
        "views2025",
        "views2026",
        "views2027",
        "syn2025",
        "syn2026",
        "syn2027",
        "prediction2025",
        "prediction2026",
        "prediction2027",
    ]
)

markdown = mistune.create_markdown(plugins=["table"])
matrix = markdown((P / "MATRIX.md").read_text(encoding="utf8"))
svg = (P / "architecture.svg").read_text(encoding="utf8")
screen = (P / "report.in.html").read_text(encoding="utf8")
parts = read("composition.csv")
fields = list(parts.columns[5:])
layout = avg(
    avg(parts, ["domain", "panel", "file"], fields), ["domain", "panel"], fields
)
values = dict(
    composition=tab(layout),
    viewtable=tab(viewtab),
    eventtable=tab(eventtab),
    coord=tab(ctab),
    drift=tab(shift, 10),
    public=tab(perf.query("panel=='public'").drop(columns="panel")),
    query=tab(perf.query("panel=='query' and method!='S'").drop(columns="panel")),
    paired=tab(
        paired_seeds.query(
            "domain in ['PSM','SMD'] and panel=='query' and method=='E-U − E-S'"
        )
        .drop(columns=["panel", "method"])
        .round(11),
        11,
    ),
    system=tab(
        syn.query("experiment in ['timing','weak','control'] and level=='system'").drop(
            columns="level"
        )
    ),
    local=tab(
        syn.query("experiment in ['timing','weak'] and level=='local'").drop(
            columns="level"
        )
    ),
    groups=tab(group),
    diag=tab(diag),
    src=tab(src),
    cost=tab(cost),
    resp=tab(resp),
    risk=tab(risk),
    matrix=matrix,
    svg=svg,
    files=files,
    public_pairs=tab(
        paired_seeds.query("panel=='public' and method=='E-S − Time'").drop(
            columns=["method", "panel"]
        )
    ),
)
for key, value in values.items():
    assert "{{" + key + "}}" in screen
    screen = screen.replace("{{" + key + "}}", value)
assert "{{" not in screen
(P / "report.html").write_text(screen, encoding="utf8")
print(
    "verified",
    len(full),
    "rows",
    len(e),
    "event/seed pairs",
    len(json.loads((P / "index.json").read_text())["banks"]),
    "banks",
)
