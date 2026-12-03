"""Interpret the locked endpoints, including disadvantageous devices and event-free shifts."""

from pathlib import Path
import pandas as pd
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "docs/experiments/protected_target_response"


def main():
    inf = pd.read_csv(OUT / "influence.csv")
    keys = ["task", "version", "scope"]
    sums = inf.groupby(keys + ["role"])[
        ["exposures", "raw_mass", "weighted_mass"]
    ].sum()
    totals = sums.xs("all", level="role")
    shares = (
        sums.div(totals)
        .reset_index()
        .rename(
            columns={
                "exposures": "exposure_fraction",
                "raw_mass": "raw_mass_fraction",
                "weighted_mass": "weighted_mass_fraction",
            }
        )
    )
    stats = (
        inf.groupby(keys + ["role"])[
            ["grad_max", "mean_weight", "cos_to_step", "cos_to_batch"]
        ]
        .agg(
            {
                "grad_max": "max",
                "mean_weight": "mean",
                "cos_to_step": "mean",
                "cos_to_batch": "mean",
            }
        )
        .reset_index()
    )
    shares.merge(stats, on=keys + ["role"]).to_csv(
        OUT / "gradient_strata.csv", index=False
    )
    normal = pd.read_csv(OUT / "normal_response.csv")
    m = ["self_MSE", "conditional_MSE", "peer_MSE_reduction", "response_RMS2"]
    ix = [normal.task, normal.seed, normal["mode"]]
    n = (
        normal[m]
        .mul(normal.windows, axis=0)
        .groupby(ix)
        .sum()
        .div(normal.windows.groupby(ix).sum(), axis=0)
        .reset_index()
    )
    n["domain"] = np.where(n.task.str.startswith("machine"), "SMD", n.task)
    n.groupby(["domain", "mode"])[m].mean().to_csv(OUT / "normal_peer_summary.csv")
    p = pd.read_csv(OUT / "context_summary.csv.gz")
    p.groupby(["task", "receiver", "region", "method"]).mean(numeric_only=True).to_csv(
        OUT / "context_by_task.csv.gz"
    )
    paired = pd.read_csv(OUT / "paired_entity.csv")
    ds = paired[
        (paired.cohort == "all")
        & (paired.domain == "SMD")
        & (paired.name.isin(["U minus replay", "cal_U minus cal_replay"]))
    ].pivot_table(index="task", columns="name", values="AP")
    a = shares.query("scope=='weight_le_half' and role=='clean72'").pivot(
        index="task", columns="version", values="raw_mass_fraction"
    )
    ds.join(a.add_prefix("event_free_raw_mass_fraction_")).sort_values(
        "cal_U minus cal_replay"
    ).to_csv(OUT / "device_objective_effects.csv")
    risk = pd.read_csv(OUT / "normal_entity.csv")
    absolute = pd.read_csv(OUT / "entity.csv")
    old = pd.read_csv(OUT.parent / "normal_evidence" / "published_entity.csv")
    z = (
        old[(old["name"] == "Z") & (old.panel == "query")]
        .set_index(["task", "seed"])
        .AP
    )
    alignment = []
    for mode in ("N", "U", "replay"):
        ix = ["task", "seed"]
        nz = risk[risk["mode"] == "Z"].set_index(ix)
        nm = risk[risk["mode"] == mode].set_index(ix)
        tab = (
            nz[["level_MSE", "response_MSE", "NLL"]]
            - nm[["level_MSE", "response_MSE", "NLL"]]
        ).add_suffix("_improvement")
        tab["query_AP_change"] = absolute[absolute.name == mode].set_index(ix).AP - z
        assert len(tab) == 90 and tab.notna().all().all()
        alignment.append(tab.reset_index().assign(mode=mode))
    pd.concat(alignment).to_csv(OUT / "normal_to_query.csv", index=False)
    figure()


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained")
    q = pd.read_csv(OUT / "target.csv").query("cohort=='all'")
    methods = ["Z", "cal_U", "U", "cal_replay", "replay", "N"]
    for domain, mark in [("PSM", "o"), ("SWAT", "s"), ("SMD", "^")]:
        v = q[q.domain.eq(domain)].set_index("model").loc[methods]
        ax[0].errorbar(
            range(len(v)), v.AP, yerr=v.AP_sd, marker=mark, capsize=2, label=domain
        )
    ax[0].set_xticks(
        range(6), ["Z", "3p U", "10p U", "3p replay", "10p replay", "N"], rotation=22
    )
    ax[0].set_ylabel("Isolated QUERY AP")
    ax[0].legend(frameon=False)
    t = (
        pd.read_csv(OUT / "transition_curves.csv.gz")
        .query("task=='SWAT'")
        .groupby("offset_bin")
        .mean(numeric_only=True)
    )
    for name, label in [
        ("level", "Observed"),
        ("Z", "Source Z"),
        ("U", "Adapted U"),
        ("probe_permitted_peers", "Peer-history diagnostic"),
    ]:
        ax[1].plot(t.index, t[name], label=label)
    ax[1].axvline(0, color=".7", lw=0.8)
    ax[1].set_xlabel("Endpoint offset from diagnostic change")
    ax[1].set_ylabel("AIT201 block level (scaler units)")
    ax[1].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "conditional_update.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
