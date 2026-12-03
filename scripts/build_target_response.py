"""Build same-axis permission and objective contrasts from new and archived sealed banks."""

from pathlib import Path
import numpy as np
import pandas as pd
from build_normal_evidence import M, formatted, summarize

DOC = Path(__file__).resolve().parents[1] / "docs" / "experiments"
OUT = DOC / "protected_target_response"
OLD = DOC / "normal_evidence"


def domain(x):
    return x.task.where(~x.task.str.startswith("machine"), "SMD")


def main():
    old = (
        pd.read_csv(OLD / "published_entity.csv")
        .query("variant=='normal_evidence' and panel=='query'")
        .copy()
    )
    new = pd.read_csv(OUT / "entity.csv")
    idx = ["task", "seed", "panel", "start", "stop", "positives"]
    assert set(new.panel) == {"query"}
    z = old[old.name == "Z"]
    assert len(z) == 90 and not new.duplicated(idx + ["name"]).any()
    assert len(new.merge(z[idx], on=idx, validate="many_to_one")) == len(new)
    for init in ("source", "random"):
        ids = old[old.init == init][["task", "seed", "parent"]].drop_duplicates()
        target = new[new.init == init]
        assert len(
            target.merge(ids, on=["task", "seed", "parent"], validate="many_to_one")
        ) == len(target)
    eligible = set(new[new.name == "F"].task)
    assert eligible == set(old[old.name == "F"].task) and len(eligible) == 12
    old["name"] = np.where(old.name == "Z", "Z", "cal_" + old.name)
    data = pd.concat([old, new], ignore_index=True)
    data["domain"] = domain(data)
    rights = {
        "Z": "Frozen TEP + HAI",
        "N": "Known-normal target FIT + source replay",
        "U": "Mixed U-FIT robust + source replay",
        "replay": "Mixed U-FIT ordinary + source replay",
        "F": "One event + normal support + source replay",
        "normal_support": "Normal support + source replay",
        "random_F": "Same event/support + source replay, random parent",
    }
    tables = []
    paired = []
    devices = []
    for cohort, subset in (
        ("all", data[data.name.isin(["Z", "U", "N", "replay", "cal_U", "cal_replay"])]),
        ("support eligible", data[data.task.isin(eligible)]),
    ):
        t = summarize(subset).assign(cohort=cohort)
        assert (t[t.domain == "SMD"].entities == (28 if cohort == "all" else 10)).all()
        t["rights"] = t.model.str.replace("^cal_", "", regex=True).map(rights)
        t["permissions"] = np.where(
            t.model == "Z",
            "frozen",
            np.where(
                t.model.str.startswith("cal_"),
                "calibration",
                "level/response + calibration",
            ),
        )
        tables.append(t)
        configs = [
            ("U", "Z"),
            ("replay", "Z"),
            ("N", "Z"),
            ("U", "cal_U"),
            ("replay", "cal_replay"),
            ("U", "replay"),
            ("cal_U", "cal_replay"),
        ]
        if cohort == "support eligible":
            configs += [
                ("F", "Z"),
                ("normal_support", "Z"),
                ("F", "normal_support"),
                ("F", "random_F"),
                ("F", "cal_F"),
                ("normal_support", "cal_normal_support"),
                ("random_F", "cal_random_F"),
            ]
        frames = {
            name: g.set_index(["domain"] + idx)[M] for name, g in subset.groupby("name")
        }
        comparisons = {a + " minus " + b: frames[a] - frames[b] for a, b in configs}
        comparisons["permission by objective interaction"] = (
            frames["U"] - frames["replay"]
        ) - (frames["cal_U"] - frames["cal_replay"])
        for label, frame in comparisons.items():
            x = frame.reset_index().assign(name=label, cohort=cohort)
            assert x[M].notna().all().all()
            devices.append(x)
            paired.append(summarize(x).assign(cohort=cohort))
    devices = pd.concat(devices)
    devices.to_csv(OUT / "paired_entity.csv", index=False)
    s = devices[devices.domain == "SMD"].groupby(["cohort", "name", "task"]).AP.mean()
    rows = []
    for (cohort, label), a in s.groupby(level=[0, 1]):
        gain = a.clip(lower=0)
        rows.append(
            dict(
                cohort=cohort,
                name=label,
                devices=len(a),
                mean=a.mean(),
                median=a.median(),
                wins=(a > 0).sum(),
                ties=(a == 0).sum(),
                losses=(a < 0).sum(),
                largest_gain_share=gain.max() / gain.sum() if gain.sum() else np.nan,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "smd_spread.csv", index=False)

    # Each row of the normal diagnostic covers a nonoverlapping batch of SELECT endpoints.
    d = pd.read_csv(OUT / "normal.csv")
    d["domain"] = domain(d)
    keys = [
        "level_MAE",
        "level_MSE",
        "response_MSE",
        "full_MSE",
        "displacement_RMS2",
        "NLL",
    ]
    normal = (
        d[keys]
        .mul(d.windows, axis=0)
        .groupby([d.domain, d.task, d.seed, d["mode"]])
        .sum()
        .div(d.groupby(["domain", "task", "seed", "mode"]).windows.sum(), axis=0)
        .reset_index()
    )
    normal["RMS_mean_displacement"] = np.sqrt(normal.displacement_RMS2)
    normal.to_csv(OUT / "normal_entity.csv", index=False)
    norm = (
        normal.groupby(["domain", "seed", "mode"])[keys + ["RMS_mean_displacement"]]
        .mean()
        .groupby(level=[0, 2])
        .mean()
        .reset_index()
    )
    norm.to_csv(OUT / "normal_summary.csv", index=False)

    p = pd.read_csv(OUT / "mechanism_entity.csv.gz")
    p = p[p.init == "source"].copy()
    p["domain"] = domain(p)
    by = (
        p.groupby(["domain", "task", "seed", "mode", "bank", "end", "contrast"])
        .auc.mean()
        .reset_index()
    )
    panels = []
    for scope, group in (
        ("full cohort", by[~by["mode"].isin(["F", "normal_support"])]),
        ("support eligible", by[by.task.isin(eligible) | by.task.eq("source")]),
    ):
        keys = ["domain", "mode", "bank", "end", "contrast"]
        agg = (
            group.groupby(keys + ["seed"])
            .auc.mean()
            .groupby(level=list(range(5)))
            .agg(["mean", "std"])
        )
        agg["entities"] = group.groupby(keys).task.nunique()
        panels.append(agg.reset_index().assign(cohort=scope))
    mk = pd.concat(panels, ignore_index=True)
    mk.to_csv(OUT / "mechanism_summary.csv", index=False)
    public = pd.read_csv(OLD / "table1.csv")
    transfer = pd.concat(tables)
    text = [
        "# Normal response adaptation",
        "",
        "All results use original permissions and axes. Public Z and public comparators are reused unchanged. SMD is averaged within seed before the sample SD is calculated. Normal FIT training is a separate permission. Eighteen SMD devices have unavailable F.",
        "",
    ]
    tex = []
    for name, df in (
        ("public", public),
        ("target", transfer),
        ("paired", pd.concat(paired)),
    ):
        df.to_csv(OUT / (name + ".csv"), index=False)
        t = formatted(df)
        text += ["## " + name, "", t.to_markdown(index=False), ""]
        tex.append(t.to_latex(index=False, escape=True))
    for name, t in (("Normal SELECT", norm), ("Controlled system AUC", mk)):
        text += ["## " + name, "", t.round(5).to_markdown(index=False), ""]
        tex.append(t.round(5).to_latex(index=False, escape=True))
    (OUT / "TABLES.md").write_text("\n".join(text), encoding="utf-8")
    (OUT / "tables.tex").write_text("\n\n".join(tex), encoding="utf-8")


if __name__ == "__main__":
    main()
