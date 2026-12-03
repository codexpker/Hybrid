"""Publication panels and paired device concentration for the common-state receiver."""

import numpy as np
import pandas as pd
from build_operating_state import build, D
from build_normal_reference import MET

OUT = D.parent / "receiver_coherent"


def distribution(df):
    rows = []
    for keys, g in df.groupby(["panel", "cohort", "contrast", "seed"]):
        for metric in MET:
            v = g[metric]
            positive = v[v > 0]
            mass = positive.sum()
            rows.append(
                dict(zip(["panel", "cohort", "contrast", "seed"], keys))
                | dict(
                    metric=metric,
                    n=len(v),
                    mean=v.mean(),
                    median=v.median(),
                    wins=(v > 0).sum(),
                    ties=(v == 0).sum(),
                    losses=(v < 0).sum(),
                    top1_positive_share=positive.max() / mass if mass else np.nan,
                    top3_positive_share=positive.nlargest(3).sum() / mass
                    if mass
                    else np.nan,
                )
            )
    return pd.DataFrame(rows)


def contributions():
    panels = []
    affected_panels = []
    for arm in ("response_adaptive", "coherent_full"):
        traces = pd.read_csv(OUT / f"{arm}_receivers.csv.gz")
        by_view = ["seed", "bank", "end", "lag", "noise", "view", "record"]
        traces["system"] = traces.groupby(by_view).contribution.transform("sum")
        hit = traces[traces.affected].copy()
        hit["other"] = hit.system - hit.contribution
        hit["when_selected"] = hit.contribution.where(hit.selected)
        g = hit.groupby(by_view[:-1])
        affected_panels.append(
            g[
                [
                    "local",
                    "selected",
                    "when_selected",
                    "contribution",
                    "other",
                    "system",
                    "residual_mse",
                    "energy",
                ]
            ]
            .mean()
            .assign(arm=arm, records=g.size())
            .reset_index()
        )
        data = traces[traces.bank == "platform"].copy()
        keys = ["seed", "end", "lag", "noise", "record", "column"]
        clean = data[data.view == "clean"][keys + ["origin", "residual_mse"]].rename(
            columns={"origin": "clean_origin", "residual_mse": "clean_mse"}
        )
        data = data.merge(clean, on=keys, validate="many_to_one")
        sign = np.sign(data.dx)
        data["delta_origin"] = sign * (data.origin - data.clean_origin)
        data["delta_state_ex_origin"] = sign * data.dstate - data.delta_origin
        for field in ("dx", "dstate", "dpeer", "dmu", "unexplained"):
            data[f"aligned_{field}"] = sign * data[field]
        np.testing.assert_allclose(data.dx - data.dmu, data.unexplained, atol=2e-6)
        np.testing.assert_allclose(data.dpeer + data.dstate, data.dmu, atol=2e-6)
        by = ["seed", "end", "view"]
        data["system_mass"] = data.groupby(by).contribution.transform("sum")
        data["share"] = data.contribution / data.system_mass
        group = data.groupby(by + ["role"])
        means = group[
            [
                "delta_origin",
                "delta_state_ex_origin",
                "aligned_dx",
                "aligned_dstate",
                "aligned_dpeer",
                "aligned_dmu",
                "aligned_unexplained",
                "clean_mse",
                "residual_mse",
                "energy",
                "clean_precision_energy",
                "selected",
                "contribution",
            ]
        ].mean()
        panels.append(
            means.assign(arm=arm, system_share=group.share.sum()).reset_index()
        )
    pd.concat(affected_panels, ignore_index=True).to_csv(
        OUT / "affected_topset.csv", index=False
    )
    pd.concat(panels, ignore_index=True).to_csv(
        OUT / "platform_accounting.csv", index=False
    )


def mechanism_table():
    cells = pd.read_csv(OUT / "mechanism_seeds.csv")
    fixed = cells[(cells.readout == "deployed") & (cells.end == 191)]
    if fixed.empty:
        raise ValueError(
            f"Missing deployed mechanism rows among {cells.readout.unique()}"
        )
    direct = pd.read_csv(OUT / "coherent_full_interventions.csv").query(
        "intervention=='deployed'"
    )
    direct["bank"] = direct.bank.map({"lag": "response", "platform": "state"})
    probe = pd.read_csv(OUT / "probe.csv").query(
        "arm=='coherent_full' and readout=='deployed'"
    )
    keys = ["seed", "bank", "end", "lag", "noise", "contrast"]
    direct = direct.melt(
        id_vars=keys,
        value_vars=["local", "system"],
        var_name="unit",
        value_name="trace_auc",
    )
    check = direct.merge(probe, on=keys + ["unit"], validate="one_to_one")
    assert len(check) == len(direct)
    # A single pair can swap rank under float32 versus NumPy reductions.
    assert (check.auc - check.trace_auc).abs().max() <= 1 / 96**2 + 1e-8
    table = (
        fixed.groupby(["bank", "contrast", "unit", "arm"])
        .auc.agg(["mean", "std", "count"])
        .reset_index()
    )
    table.to_csv(OUT / "mechanism_ablation.csv", index=False)
    with (OUT / "TABLES.md").open("a", encoding="utf8") as f:
        f.write(
            "\n## Matched mechanism controls at the final endpoint\n\nAll three source seeds are kept. Lag records are equally weighted across the fixed lag and noise cells within each seed.\n\n"
            + table.to_markdown(index=False, floatfmt=".5f")
            + "\n"
        )
    with (OUT / "tables.tex").open("a", encoding="utf8") as f:
        f.write(
            "\n"
            + table.to_latex(
                index=False,
                escape=True,
                float_format=lambda x: f"{x:.5f}",
                caption="Matched controls on the archived mechanism records",
            )
        )


def main():
    build(OUT, coherent=True)
    metrics = pd.read_csv(OUT / "entity.csv")
    machines = sorted(t for t in metrics.task.unique() if t.startswith("machine-"))
    eligible = metrics.query("panel=='query' and name=='F'").groupby("task")[MET].mean()
    machine_f = eligible.reindex(machines).rename_axis("device").reset_index()
    machine_f.insert(1, "eligible", machine_f.device.isin(eligible.index))
    assert len(machine_f) == 28 and machine_f.eligible.sum() == 10
    machine_f.to_csv(OUT / "smd_f_coverage.csv", index=False, na_rep="NA")
    contributions()
    mechanism_table()
    pairs = pd.read_csv(OUT / "paired_entities.csv").query("domain=='SMD'")
    avg = (
        pairs.groupby(["panel", "cohort", "contrast", "task"], as_index=False)[MET]
        .mean()
        .assign(seed="seed-mean")
    )
    concentration = distribution(pd.concat([pairs, avg], ignore_index=True))
    concentration.to_csv(OUT / "device_distribution.csv", index=False)
    focus = concentration.query(
        "seed=='seed-mean' and metric=='AP' and contrast in ['coherent_full minus previous_state','U minus replay','U minus Z','F minus normal_support','F minus random_F']"
    )[
        [
            "panel",
            "cohort",
            "contrast",
            "n",
            "mean",
            "median",
            "wins",
            "losses",
            "top3_positive_share",
        ]
    ]
    with (OUT / "TABLES.md").open("a", encoding="utf8") as f:
        f.write(
            "\n## SMD device heterogeneity\n\nEach machine first averages its three matched seed differences. The last column gives the largest three positive gains as a share of total positive gains. It excludes negative mass only from this concentration statistic; the mean and median retain all machines.\n\n"
            + focus.to_markdown(index=False, floatfmt=".5f")
            + "\n"
        )
    with (OUT / "tables.tex").open("a", encoding="utf8") as f:
        f.write(
            "\n"
            + focus.to_latex(
                index=False,
                escape=True,
                float_format=lambda x: f"{x:.5f}",
                caption="SMD paired device distribution and concentration",
            )
        )
    n = pd.read_csv(OUT / "normal_receivers.csv.gz")
    n["domain"] = np.select(
        [
            n.task.str.startswith("source-0"),
            n.task.str.startswith("source-1"),
            n.task.str.startswith("machine"),
            n.task.str.startswith("PSM"),
        ],
        ["TEP", "HAI", "SMD", "PSM"],
        default="SWaT",
    )
    g = n.groupby(["arm", "domain", "task", "seed", "peer_mass"])
    panel = g.agg(
        receivers=("column", "count"),
        observations=("n", "sum"),
        q50=("q50", "median"),
        q95=("q95", "median"),
        low_channel_q95=("q95", lambda x: x.quantile(0.1)),
        high_channel_q95=("q95", lambda x: x.quantile(0.9)),
        strongest_receiver_top_rate=("top_rate", "max"),
        channel_mse=("mse", "mean"),
    ).reset_index()
    panel.to_csv(OUT / "normal_comparability.csv", index=False)


if __name__ == "__main__":
    main()
