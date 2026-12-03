"""Publication tables and paired mechanism figures from frozen full-precision observations."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from build_operating_state import build, D
from build_coherent_state import distribution
from build_normal_reference import MET

OUT = D.parent / "receiver_increment"
ARMS = ("coherent_full", "increment_full")


def both(file, arms=ARMS):
    return pd.concat(
        [pd.read_csv(OUT / f"{arm}_{file}.csv") for arm in arms], ignore_index=True
    )


def normal_risk():
    risk = both("risk", (*ARMS, "increment_uniform", "increment_joint"))
    numeric = [
        "mse",
        "base_mse",
        "nll",
        "base_nll",
        "mean_only_nll",
        "precision_effect",
        "weight",
        "gain",
        "mse_wins",
    ]
    weighted = risk[numeric].multiply(risk.n, axis=0)
    keys = ["arm", "domain", "seed", "view", "disjoint_select"]
    totals = pd.concat((risk[keys + ["n"]], weighted), axis=1).groupby(keys).sum()
    result = (
        totals[numeric]
        .div(totals.n, axis=0)
        .assign(receiver_blocks=totals.n)
        .reset_index()
    )
    result["mse_change"] = result.mse - result.base_mse
    result["mean_nll_change"] = result.mean_only_nll - result.base_nll
    result["nll_change"] = result.nll - result.base_nll
    result.to_csv(OUT / "prediction_risk_seeds.csv", index=False)
    return result


def mechanism_figure(risk):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    colors = ["#486886", "#c0522c"]
    for j, arm in enumerate(ARMS):
        for i, dom in enumerate(["TEP", "HAI"]):
            a = risk.query("arm==@arm and domain==@dom and view=='mix'")
            axes[0].scatter(
                i + (-0.11 if j == 0 else 0.11) + np.linspace(-0.025, 0.025, len(a)),
                a.mse_change,
                color=colors[j],
                s=28,
                label=["Previous", "Revised"][j] if i == 0 else None,
            )
    axes[0].axhline(0, lw=0.8, color="black")
    axes[0].set(
        xticks=[0, 1],
        xticklabels=["TEP*", "HAI"],
        ylabel="MSE(full) − MSE(own)",
        title="Normal prediction increment",
    )
    axes[0].legend(fontsize=8)
    new = pd.read_csv(OUT / "probe.csv")
    old = pd.read_csv(D.parent / "receiver_coherent/probe.csv")
    for j, frame in enumerate([old, new]):
        arm = ARMS[j]
        d = (
            frame[frame.arm == arm]
            .query("readout=='deployed' and contrast=='delay-propagated'")
            .groupby(["lag", "unit", "seed"])
            .auc.mean()
            .reset_index()
        )
        for unit, style in [("local", "--"), ("system", "-")]:
            u = d[d.unit == unit].groupby("lag").auc.mean()
            axes[1].plot(
                u.index,
                u.values,
                style,
                color=colors[j],
                marker="o",
                label=f"{['Previous', 'Revised'][j]} {unit}",
            )
    axes[1].axhline(0.5, lw=0.8, color="grey")
    axes[1].set(
        xticks=[4, 8, 16],
        ylim=(0, 1),
        xlabel="Physical lag",
        ylabel="AUC",
        title="Delay vs normal propagation",
    )
    axes[1].legend(fontsize=7)
    p = (
        pd.read_csv(OUT / "paired_entities.csv")
        .query(
            "domain=='SMD' and cohort=='eligible' and contrast in ['F minus normal_support','F minus random_F']"
        )
        .groupby(["task", "contrast"])
        .AP.mean()
        .unstack()
        .sort_index()
    )
    for j, col in enumerate(["F minus normal_support", "F minus random_F"]):
        axes[2].scatter(
            p[col],
            np.arange(len(p)) + (j - 0.5) * 0.15,
            label=["Event ranking", "Initialization"][j],
            s=20,
            color=colors[j],
        )
    axes[2].axvline(0, lw=0.8, color="black")
    axes[2].set(
        yticks=np.arange(len(p)),
        yticklabels=[x.replace("machine-", "") for x in p.index],
        xlabel="Paired AP difference",
        title="Eligible SMD devices",
    )
    axes[2].legend(fontsize=7)
    fig.savefig(OUT / "mechanisms.png", dpi=170)
    plt.close(fig)


def main():
    build(OUT, increment=True)
    pairs = pd.read_csv(OUT / "paired_entities.csv").query("domain=='SMD'")
    avg = (
        pairs.groupby(["panel", "cohort", "contrast", "task"], as_index=False)[MET]
        .mean()
        .assign(seed="seed-mean")
    )
    conc = distribution(pd.concat([pairs, avg], ignore_index=True))
    conc.to_csv(OUT / "device_distribution.csv", index=False)
    entities = pd.read_csv(OUT / "entity.csv")
    smd = entities[entities.task.str.startswith("machine-")]
    all_devices = sorted(smd.task.unique())
    eligible = set(smd.loc[smd.name == "F", "task"])
    pd.DataFrame(
        {
            "task": all_devices,
            "F_eligible": [device in eligible for device in all_devices],
            "F_seeds": [3 if device in eligible else np.nan for device in all_devices],
        }
    ).to_csv(OUT / "smd_f_coverage.csv", index=False, na_rep="NA")
    risk = normal_risk()
    support = (
        both("support")
        .groupby(["arm", "panel", "mode", "seed"], as_index=False)
        .mean(numeric_only=True)
    )
    support.to_csv(OUT / "support_generalization.csv", index=False)
    rank = (
        both("rank")
        .groupby(["arm", "mode", "seed"], as_index=False)
        .mean(numeric_only=True)
    )
    rank.to_csv(OUT / "support_ranking.csv", index=False)
    trace = pd.read_csv(OUT / "increment_full_receivers.csv.gz")
    by = ["seed", "bank", "end", "lag", "noise", "view", "record"]
    trace["system"] = trace.groupby(by).contribution.transform("sum")
    trace["other"] = trace.system - trace.contribution
    affect = (
        trace[trace.affected]
        .groupby(by[:-1])[
            ["selected", "contribution", "other", "local", "system", "residual_mse"]
        ]
        .mean()
    )
    affect.to_csv(OUT / "affected_receiver.csv")
    plat = (
        trace.query("bank=='platform'")
        .groupby(["seed", "end", "view", "role"])
        .agg(
            contribution=("contribution", "sum"),
            mse=("residual_mse", "mean"),
            selected=("selected", "mean"),
            prediction_shift=("dmu", lambda x: x.abs().mean()),
            observed_shift=("dx", lambda x: x.abs().mean()),
        )
        .reset_index()
    )
    plat["score_share"] = plat.contribution / plat.groupby(
        ["seed", "end", "view"]
    ).contribution.transform("sum")
    plat.to_csv(OUT / "plateau_roles.csv", index=False)
    mechanism_figure(risk)
    papers = []
    source = (
        risk[risk.view == "mix"]
        .groupby(["domain", "arm"])[
            [
                "base_mse",
                "mse",
                "mse_change",
                "mean_nll_change",
                "precision_effect",
                "nll_change",
            ]
        ]
        .mean()
        .reset_index()
    )
    papers.append(("Normal own and full predictions, three-seed means", source))
    cells = pd.read_csv(OUT / "mechanism_seeds.csv").query(
        "end==191 and readout=='deployed'"
    )
    control = (
        cells.groupby(["bank", "contrast", "arm", "unit"])
        .auc.agg(["mean", "std", "count"])
        .reset_index()
    )
    control.to_csv(OUT / "mechanism_controls.csv", index=False)
    compact = (
        control.query(
            "unit=='system' and contrast in ['delay-propagated','weak-clean','violation-propagated']"
        )
        .pivot(index="arm", columns="contrast", values="mean")
        .reset_index()
    )
    papers.append(("Complete trained controls on the fixed response banks", compact))
    for title, table in papers:
        with (OUT / "TABLES.md").open("a", encoding="utf8") as f:
            f.write(
                "\n## "
                + title
                + "\n\n"
                + table.to_markdown(index=False, floatfmt=".5f")
                + "\n"
            )
        with (OUT / "tables.tex").open("a", encoding="utf8") as f:
            f.write(
                table.to_latex(
                    index=False, float_format=lambda x: f"{x:.5f}", caption=title
                )
            )
    focus = conc.query(
        "seed=='seed-mean' and metric=='AP' and ((cohort=='all' and contrast in ['increment_full minus previous_state','U minus replay','U minus Z']) or (cohort=='eligible' and contrast in ['F minus normal_support','F minus random_F','normal_support minus Z']))"
    )[
        [
            "contrast",
            "n",
            "mean",
            "median",
            "wins",
            "ties",
            "losses",
            "top3_positive_share",
        ]
    ]
    with (OUT / "TABLES.md").open("a", encoding="utf8") as f:
        f.write(
            "\n## SMD device distribution\n\nDifferences are averaged within device over seeds. The largest three positive gains are divided by total positive mass. All devices enter the mean, median and sign count.\n\n"
            + focus.to_markdown(index=False, floatfmt=".5f")
            + "\n\n![Normal prediction increment, lag detection, and SMD event effects](mechanisms.png)\n\n*TEP diagnostics reuse source selection records. The HAI panel excludes checkpoint-selection footprints. Each point in the first panel represents one source network. The delay curves average both archived noise settings and all three seeds.\n"
        )
    with (OUT / "tables.tex").open("a", encoding="utf8") as f:
        f.write(
            focus.to_latex(
                index=False,
                float_format=lambda x: f"{x:.5f}",
                caption="SMD per-device paired AP differences",
            )
        )


if __name__ == "__main__":
    main()
