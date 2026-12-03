"""Render the operating-state experiment from sealed full-precision entity and probe CSVs."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from build_normal_reference import MET, DOM, LABEL, fmt
from build_anchored_receiver import render

D = Path(__file__).resolve().parents[1] / "docs/experiments/receiver_operating_state"


def build(
    destination=D, *, response=False, coherent=False, increment=False, envelope=False
):
    increment = increment or envelope
    coherent = coherent or increment
    response = response or coherent
    D = destination
    full = "response_adaptive" if response else "adaptive"
    controls = (
        [
            "response_rolling",
            "response_time",
            "response_fourier",
            "without_dc",
            "no_peer_response",
        ]
        if response
        else ["time", "fourier", "interval", "no_peer_response"]
    )
    if coherent:
        full = "coherent_full"
        controls = [
            "coherent_origin",
            "coherent_role_prec",
            "coherent_forced",
            "coherent_time_repr",
            "coherent_time_prec",
            "no_peer_response",
        ]
    if increment:
        full = "increment_full"
        controls = [
            "increment_uniform",
            "increment_joint",
            "increment_time_repr",
            "increment_time_prec",
            "no_peer_response",
        ]
    if envelope:
        full = "envelope_full"
        controls = [
            "envelope_uncapped",
            "envelope_time_repr",
            "envelope_time_prec",
            "no_peer_response",
        ]
    df = pd.read_csv(D / "entity.csv")
    elig = set(df[df.name == "F"].task)
    eligibility = D.parent / "timeradar_history_smd28/F_support_eligibility.json"
    machines = json.loads(eligibility.read_text(encoding="utf8"))["domains"]
    assert elig == {"PSM", "SWAT"} | {m["entity"] for m in machines if m["eligible"]}
    updates = pd.read_csv(D / "updates.csv")
    assert not updates.duplicated(["task", "seed", "mode", "init"]).any()
    mixed = updates["mode"].isin(["U", "replay", "ordinary32", "fixed_state"])
    assert mixed.sum() == 360 and (updates.loc[mixed, "steps"] == 2000).all()
    assert len(updates[~mixed]) == 108 and (updates.loc[~mixed, "steps"] == 240).all()
    assert set(updates.loc[~mixed, "task"]) == elig
    df["method"] = np.where(
        df.panel == "public", np.where(df.name == "Z", df.variant, df.name), df.name
    )
    df["domain"] = np.where(df.task.str.startswith("machine-"), "SMD", df.task)
    old = (
        pd.read_csv(D.parent / "receiver_metric_shape/entity.csv")
        .query("name=='A_drop' and panel=='public'")
        .copy()
    )
    old["method"] = "old_directional"
    old["domain"] = np.where(old.task.str.startswith("machine-"), "SMD", old.task)
    previous = []
    if response:
        earlier = (
            pd.read_csv(
                D.parent
                / (
                    "receiver_increment/entity.csv"
                    if envelope
                    else "receiver_coherent/entity.csv"
                    if increment
                    else "receiver_response/entity.csv"
                    if coherent
                    else "receiver_operating_state/entity.csv"
                )
            )
            .query(
                "panel=='public' and name=='Z' and variant=='increment_full'"
                if envelope
                else "panel=='public' and name=='Z' and variant=='coherent_full'"
                if increment
                else "panel=='public' and name=='Z' and variant=='response_adaptive'"
                if coherent
                else "panel=='public' and name=='Z' and variant=='adaptive'"
            )
            .copy()
        )
        earlier["method"] = "previous_state"
        earlier["domain"] = np.where(
            earlier.task.str.startswith("machine-"), "SMD", earlier.task
        )
        previous.append(earlier)
    joint = pd.concat([df, old, *previous], ignore_index=True)
    assert (
        joint.groupby(["panel", "task"])[["start", "stop", "positives"]]
        .nunique()
        .to_numpy()
        .max()
        == 1
    )
    macros = []
    pairs = []
    all_query = ["Z", "U", "replay", "ordinary32", "fixed_state"]
    for panel, cohort, g in [
        ("public", "all", joint[joint.panel == "public"]),
        ("query", "all", df[(df.panel == "query") & df.name.isin(all_query)]),
        ("query", "eligible", df[(df.panel == "query") & df.task.isin(elig)]),
    ]:
        grp = g.groupby(["method", "domain", "seed"])
        avg = grp[MET].mean().assign(entities=grp.task.nunique()).reset_index()
        assert (
            avg.entities
            == np.where(avg.domain == "SMD", 28 if cohort == "all" else 10, 1)
        ).all()
        macros.append(avg.assign(panel=panel, cohort=cohort))
        contrasts = (
            [
                (full, k)
                for k in ["old_directional", *controls]
                + (["previous_state"] if response else [])
            ]
            if panel == "public"
            else [("U", k) for k in ["Z", "replay", "ordinary32", "fixed_state"]]
            + [
                ("replay", "Z"),
                ("F", "normal_support"),
                ("F", "random_F"),
                ("F", "Z"),
                ("normal_support", "Z"),
            ]
        )
        for a, b in contrasts:
            if not {a, b} <= set(g.method):
                continue
            left = g[g.method == a]
            right = g[g.method == b]
            keys = ["domain", "task", "seed", "start", "stop", "positives"]
            m = left.merge(right, on=keys, suffixes=("", "_b"), validate="one_to_one")
            assert len(m) == len(left) == len(right)
            m[MET] = m[MET].to_numpy() - m[[k + "_b" for k in MET]].to_numpy()
            pairs.append(
                m[keys + MET].assign(
                    panel=panel, cohort=cohort, contrast=a + " minus " + b
                )
            )
    mac = pd.concat(macros)
    mac.to_csv(D / "seed_macro.csv", index=False)
    paired = pd.concat(pairs)
    paired.to_csv(D / "paired_entities.csv", index=False)
    delta = (
        paired.groupby(["panel", "cohort", "domain", "seed", "contrast"])[MET]
        .mean()
        .reset_index()
    )
    delta.to_csv(D / "paired_seeds.csv", index=False)
    ext = pd.read_csv(D.parent / "native_fraction/external.csv")
    ext["method"] = ext.method.str.replace(r"CATCH_\d+", "CATCH", regex=True)
    prev = pd.read_csv(D.parent / "relation_residual_scale/seed_macro.csv")
    public = pd.concat([mac[mac.panel == "public"], prev, ext])
    md = [
        (
            "# Normal-source support for the conditional peer response"
            if envelope
            else "# Receiver-conditioned predictive increments"
            if increment
            else "# Same-state peer innovation and conditional uncertainty"
            if coherent
            else "# Peer-constrained operating-state receiver"
        )
        if response
        else "# Operating-state receiver comparison",
        "",
        "Raw units. Mean ± sample SD across three network seeds, after equal within-seed aggregation across all 28 SMD machines or the same ten F-eligible machines. PSM and SWaT each contribute one record per seed. Fixed or single archived assets have no seed SD. Unavailable coverage is NA. All receiver scores are released at the block endpoint.",
        "",
    ]
    tex = []

    def display(file, title, src, choices):
        rows = []
        for name, label, permission in choices:
            for domain in DOM:
                sub = src[(src.method == name) & (src.domain == domain)]
                row = dict(
                    method=name,
                    label=label,
                    rights=permission,
                    domain=domain,
                    n=len(sub),
                )
                for k in MET:
                    row[k] = sub[k].mean()
                    row[k + "_sd"] = sub[k].std()
                rows.append(row)
        pd.DataFrame(rows).to_csv(D / (file + ".csv"), index=False)
        for k in MET:
            table = []
            for name, label, permission in choices:
                sub = src[src.method == name]
                table.append(
                    [permission, label, *[fmt(sub[sub.domain == d][k]) for d in DOM]]
                )
            render(
                md,
                tex,
                title + " — " + k.replace("_", "-"),
                pd.DataFrame(table, columns=["Panel / rights", "Detector", *LABEL]),
            )

    display(
        "table1",
        "1. Public detection",
        public,
        [
            ("official", "TimeRadar", "Official / normal scaler"),
            ("DADA", "DADA", "Official / full normal scaler, W100 retrospective"),
            ("TimeRCD", "TimeRCD", "Official / FIT scaler, W5000"),
            ("LEFT", "LEFT", "Target normal / normal prefix, W192 retrospective"),
            ("CATCH", "CATCH", "Target normal / FIT scaler, W192 retrospective"),
            ("PCA", "PCA", "Target normal / FIT scaler"),
            ("Level deviation", "Level deviation", "Normal prefix statistics"),
            (
                "persistence",
                "Constrained persistence",
                "Normal source reference / target scaler",
            ),
            *(
                [
                    (
                        "previous_state",
                        "Prior predictive increment"
                        if envelope
                        else "Prior operating state",
                        "Normal sources / target scaler",
                    )
                ]
                if response
                else []
            ),
            ("endpoint_network", "Original receiver", "Normal sources / target scaler"),
            (
                "old_directional",
                "Directional projected-mean receiver",
                "Normal sources / target scaler",
            ),
            (
                full,
                "Source-supported peer response"
                if envelope
                else "Receiver-conditioned predictive increment"
                if increment
                else "Same-state conditional receiver"
                if coherent
                else "Peer-constrained state"
                if response
                else "Continuous operating state",
                "Normal sources / target scaler",
            ),
        ],
    )
    labels = (
        {
            "envelope_full": "Source-supported peer response",
            "envelope_uncapped": "Unrestricted response, matched dispersion fit",
            "envelope_time_repr": "Time-domain representation",
            "envelope_time_prec": "Time-diagonal precision",
            "no_peer_response": "Own forecast, same fitted precision",
            "Z": "Frozen source (Z)",
            "U": "Robust mixed update with replay",
            "replay": "Gaussian mixed update with replay",
            "ordinary32": "Gaussian target-only update",
            "fixed_state": "Robust replay with fixed state",
            "normal_support": "Normal support continuation",
            "F": "Single-event adaptation (F)",
            "random_F": "Single-event F, random network",
        }
        if envelope
        else {}
    )
    for cohort, group in mac[mac.panel == "query"].groupby("cohort"):
        display(
            "table2_" + cohort,
            "2. Isolated QUERY, " + cohort,
            group,
            [
                (k, labels.get(k, k), cohort)
                for k in all_query + ["normal_support", "F", "random_F"]
                if k in set(group.method)
            ],
        )
    display(
        "table3",
        "3. Matched detection ablations",
        public,
        [
            (
                k,
                labels.get(k, k),
                (
                    "Same weights"
                    if k in ("without_dc", "no_peer_response")
                    else "Matched source training"
                )
                if response
                else "Public",
            )
            for k in (
                [full, *controls]
                if response
                else ["adaptive", "interval", "time", "fourier", "no_peer_response"]
            )
        ],
    )
    for (panel, cohort), g in delta.groupby(["panel", "cohort"]):
        display(
            "delta_" + panel + "_" + cohort,
            "Paired effects: " + panel + ", " + cohort,
            g.rename(columns={"contrast": "method"}),
            [(k, k, cohort) for k in g.contrast.unique()],
        )
    pr = pd.read_csv(D / "probe.csv")
    cells = (
        pr.groupby(["bank", "end", "arm", "readout", "unit", "contrast", "seed"])[
            ["auc", "paired_difference"]
        ]
        .mean()
        .reset_index()
    )
    cells.to_csv(D / "mechanism_seeds.csv", index=False)
    summary = (
        cells.groupby(["bank", "end", "arm", "readout", "unit", "contrast"])
        .auc.agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(D / "controlled_summary.csv", index=False)
    for bank, g in cells[(cells.arm == full)].groupby("bank"):
        frame = g.pivot_table(
            index=["end", "contrast", "readout"],
            columns="unit",
            values="auc",
            aggfunc=fmt,
        ).reset_index()
        md.extend(
            [
                "## 3. " + bank + " counterexamples (AUC)",
                "",
                frame.to_markdown(index=False),
                "",
            ]
        )
        tex.append(
            frame.to_latex(
                index=False, escape=True, caption=bank + " counterexamples"
            ).replace("±", r"$\pm$")
        )
    nr = pd.read_csv(D / "normal.csv")
    nr["domain"] = np.where(nr.task.str.startswith("machine-"), "SMD", nr.task)
    cols = [
        "predicted_level",
        "mean_observation",
        "level_mae",
        "level_coverage",
        "nominal_halfwidth",
        "system_median",
        "system_p99",
        "energy_p99",
        "response_rms",
        "lag_weight_change",
    ]
    normal_panels = []
    for cohort, panel in [
        ("all", nr[nr["mode"].isin(all_query) & (nr.init == "source")]),
        ("eligible", nr[nr.task.isin(elig)]),
    ]:
        groups = panel.groupby(["domain", "variant", "init", "mode", "seed"])
        normal_panels.append(
            groups[cols].mean().assign(entities=groups.task.nunique(), cohort=cohort)
        )
    pd.concat(normal_panels).reset_index().to_csv(D / "normal_summary.csv", index=False)
    (D / "TABLES.md").write_text("\n".join(md).strip() + "\n", encoding="utf8")
    (D / "tables.tex").write_text("\n".join(tex), encoding="utf8")


if __name__ == "__main__":
    build()
