"""Publication tables and intervention summaries from immutable endpoint metrics."""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments"
OUT = ROOT / "trajectory_recovery"
JOINT = ROOT / "joint_trajectory"
RECEIVER = ROOT / "receiver_response_gap"
M = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]


def domain(s):
    return s.task.where(~s.task.str.startswith("machine"), "SMD")


def summarize(data, extra, metrics=M):
    dims = ["domain", *extra]
    a = data.groupby(dims + ["seed"], dropna=False)[metrics].mean()
    g = a.groupby(dims, dropna=False)
    return g.mean().join(g.std().add_suffix("_sd")).reset_index()


def diagnostics():
    a = pd.read_csv(OUT / "attribution_metrics.csv")
    a["domain"] = domain(a)
    summarize(a, ["variant", "panel", "name"]).to_csv(
        OUT / "density_terms.csv", index=False
    )
    j = pd.read_csv(JOINT / "entity.csv").query("variant=='full' and task=='SWAT'")
    r = a.query("task=='SWAT' and variant=='diagnostic_random' and name=='S'").assign(
        name="random_Z"
    )
    phases = pd.concat(
        [r, j[j.name.isin(["Z", "F", "normal_support", "random_F"])]], ignore_index=True
    )
    phases["domain"] = "SWAT"
    summarize(phases, ["panel", "name"]).to_csv(OUT / "swat_stages.csv", index=False)
    c = pd.read_csv(OUT / "local_chain.csv")
    c.groupby(["bank", "init", "view", "lag", "noise"])[
        ["RMSE", "variance", "selected", "effective_gain", "N", "B", "S", "system"]
    ].mean().to_csv(OUT / "chain_summary.csv")
    h = pd.read_csv(OUT / "history_shift.csv")
    h["domain"] = np.where(
        h.record.str.startswith("machine"), "SMD", h.record.str.split("-").str[0]
    )
    h["delta_score"] = h.score_after - h.score_before
    h.groupby(["model", "domain", "seed"])[
        ["delta_mean", "mean_rms", "relative_precision_change", "delta_score"]
    ].median().to_csv(OUT / "shift_summary.csv")


def main():
    diagnostics()
    df = pd.read_csv(OUT / "entity.csv")
    controls = pd.read_csv(OUT / "control_metrics.csv")
    df = pd.concat([df, controls], ignore_index=True)
    df["model"] = np.where(df.variant == "rolling", "rolling", df.name)
    locked = (
        pd.read_csv(JOINT / "entity.csv")
        .query("variant=='full' and name=='Z'")
        .assign(model="joint_previous")
    )
    rec = (
        pd.read_csv(RECEIVER / "entity.csv")
        .query("variant=='envelope_full' and name=='Z'")
        .assign(model="receiver_reference")
    )
    idx = ["task", "seed", "panel", "start", "stop", "positives"]
    assert len(df.merge(locked[idx], on=idx, validate="many_to_one")) == len(df)
    df = pd.concat([df, locked, rec], ignore_index=True)
    df["domain"] = domain(df)
    eligible = set(
        pd.read_csv(RECEIVER / "support_eligibility.csv").query("F=='available'").task
    ) | {"PSM", "SWAT"}
    assert set(df.query("name=='F'").task) == eligible and len(eligible) == 12
    tables = []
    dist = []
    pairs = []
    seeds = []
    for panel, cohort in [("public", "all"), ("query", "all"), ("query", "eligible")]:
        raw = df[df.panel.eq(panel)].copy()
        if cohort == "eligible":
            raw = raw[raw.task.isin(eligible)]
        if cohort == "all" and panel == "query":
            raw = raw[~raw.model.isin(["F", "random_F", "normal_support"])]
        assert not raw.duplicated(["model", "seed", "task"]).any()
        counts = raw.groupby(["domain", "model", "seed"]).task.nunique()
        for (dom, method, seed), n in counts.items():
            expected = (28 if cohort == "all" else 10) if dom == "SMD" else 1
            assert n == expected, (dom, method, seed, n, expected)
        assert (raw.groupby(["domain", "model"]).seed.nunique() == 3).all()
        tab = summarize(raw, ["model"]).assign(cohort=cohort, panel=panel, seeds=3)
        tab["entities"] = tab.domain.map(
            {"SMD": 28 if cohort == "all" else 10, "PSM": 1, "SWAT": 1}
        )
        tables.append(tab)
        compare = [("Z", m) for m in ["joint_previous", "receiver_reference"]]
        compare += (
            [
                ("Z", m)
                for m in [
                    "rolling",
                    "no_peer",
                    "initial_noise",
                    "raw_background",
                    "normal_NLL",
                ]
            ]
            if panel == "public"
            else [("U", "Z"), ("U", "replay"), ("replay", "Z")]
        )
        if cohort == "eligible":
            compare += [
                ("F", "Z"),
                ("F", "normal_support"),
                ("F", "random_F"),
                ("normal_support", "Z"),
            ]
        for l, r in compare:
            xy = raw[raw.model.eq(l)].merge(
                raw[raw.model.eq(r)],
                on=idx + ["domain"],
                suffixes=("_l", "_r"),
                validate="one_to_one",
            )
            for m in M:
                xy[m] = xy[m + "_l"] - xy[m + "_r"]
            xy["contrast"] = l + " minus " + r
            xy["cohort"] = cohort
            pairs.append(xy[idx + ["domain", "contrast", "cohort"] + M])
            byseed = (
                xy.groupby(["domain", "seed"])[M]
                .mean()
                .reset_index()
                .assign(panel=panel, cohort=cohort, contrast=l + " minus " + r)
            )
            seeds.append(byseed)
            s = xy[xy.domain.eq("SMD")].groupby("task").AP.mean()
            dist.append(
                dict(
                    panel=panel,
                    cohort=cohort,
                    contrast=l + " minus " + r,
                    n=len(s),
                    mean=s.mean(),
                    median=s.median(),
                    wins=(s > 0).sum(),
                    ties=(s == 0).sum(),
                    losses=(s < 0).sum(),
                    largest_abs_share=s.abs().max() / s.abs().sum(),
                )
            )
    pd.concat(pairs).to_csv(OUT / "paired_entities.csv", index=False)
    pd.concat(seeds).to_csv(OUT / "paired_seeds.csv", index=False)
    pd.DataFrame(dist).to_csv(OUT / "device_distribution.csv", index=False)
    alltab = pd.concat(tables, ignore_index=True)
    pub = alltab.query(
        "panel=='public' and model in ['Z','receiver_reference','joint_previous','no_peer']"
    ).copy()
    pub["rights"] = "Normal TEP + HAI / existing target scaler"
    pub["availability"] = "Eight-point block end"
    ext = pd.read_csv(JOINT / "table1.csv")
    ext = ext[
        ext.model.isin(
            [
                "official",
                "Level deviation",
                "LEFT",
                "TimeRCD",
                "CATCH",
                "DADA",
                "PCA",
                "persistence",
            ]
        )
    ]
    pub = pd.concat([pub, ext], ignore_index=True)
    transfer = alltab.query("panel=='query'").copy()
    mech = alltab.query(
        "panel=='public' and model not in ['joint_previous','receiver_reference']"
    ).copy()
    text = [
        "# Protected trajectory results",
        "",
        "SMD averages devices within each project seed, then reports the mean and sample SD over three seeds. Archived single runs have no seed SD. Eligibility and time panels are fixed. The 18 ineligible SMD machines have NA for F.",
        "",
    ]
    tex = []
    for title, tab, cols in [
        (
            "table1",
            pub,
            ["model", "rights", "availability", "domain", "entities", "seeds"],
        ),
        ("table2", transfer, ["model", "domain", "cohort", "entities", "seeds"]),
        ("table3", mech, ["model", "domain", "entities", "seeds"]),
    ]:
        tab[cols + M + [m + "_sd" for m in M]].to_csv(
            OUT / (title + ".csv"), index=False
        )
        nice = tab[cols].copy()
        for m in M:
            nice[m] = [
                f"{a:.4f} ± {b:.4f}" if pd.notna(b) else f"{a:.4f}"
                for a, b in zip(tab[m], tab[m + "_sd"])
            ]
        text += ["## " + title, "", nice.to_markdown(index=False), ""]
        tex.append(nice.to_latex(index=False, escape=True))
    probe = pd.read_csv(OUT / "probe.csv")
    g = (
        probe.groupby(["bank", "family", "end", "contrast", "unit", "seed"])
        .auc.mean()
        .groupby(level=list(range(5)))
    )
    summary = g.agg(["mean", "std"]).reset_index()
    summary.to_csv(OUT / "mechanism.csv", index=False)
    text += [
        "## Controlled comparisons",
        "",
        "The six lag/noise settings receive equal weight within each seed.",
        "",
        summary.round(4).to_markdown(index=False),
        "",
    ]
    tex.append(summary.round(4).to_latex(index=False, escape=True))
    ctrl = pd.read_csv(OUT / "control_probe.csv")
    by_seed = ctrl.groupby(["bank", "contrast", "arm", "seed"]).auc.mean()
    ctrl_table = by_seed.groupby(level=[0, 1, 2]).agg(["mean", "std"]).reset_index()
    ctrl_table.to_csv(OUT / "mechanism_controls.csv", index=False)
    text += [
        "## Matched response controls",
        "",
        ctrl_table.round(4).to_markdown(index=False),
        "",
    ]
    tex.append(ctrl_table.round(4).to_latex(index=False, escape=True))
    make_figure()
    (OUT / "TABLES.md").write_text("\n".join(text), encoding="utf-8")
    (OUT / "tables.tex").write_text("\n\n".join(tex), encoding="utf-8")


def make_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    terms = pd.read_csv(OUT / "density_terms.csv").query(
        "panel=='public' and variant=='diagnostic_source'"
    )
    a = terms.pivot(index="name", columns="domain", values="AP")
    ctrl = pd.read_csv(OUT / "mechanism_controls.csv").query(
        "contrast=='delay-propagated'"
    )
    b = ctrl.pivot(index="arm", columns="bank", values="mean")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for dom, color in [("PSM", "#247a79"), ("SWAT", "#bf6b29"), ("SMD", "#5065a4")]:
        axes[0].plot(
            range(4),
            a.loc[["N", "S", "old_b_N", "old_b_S"], dom],
            "o-",
            label=dom.replace("SWAT", "SWaT"),
            color=color,
        )
    axes[0].set_xticks(range(4), ["N", "N − B", "Old b\nN", "Old b\nN − B"])
    axes[0].set_ylabel("Public AP")
    axes[0].set_title("Fixed joint weights")
    axes[0].legend(frameon=False)
    keys = ["no_peer", "rolling", "protected", "initial_noise"]
    for i, (k, title) in enumerate(
        [("archived", "Archived records"), ("new_draw", "Fresh draws")]
    ):
        axes[1].scatter(
            np.arange(4) + (i - 0.5) * 0.14,
            b.loc[keys, k],
            label=title,
            marker=["o", "s"][i],
            color=["#247a79", "#bf6b29"][i],
        )
    axes[1].axhline(0.5, color=".6", linestyle="--", linewidth=1)
    axes[1].set_xticks(
        range(4), ["Self only", "Rolling\nlevel", "Protected", "Initial\nnoise"]
    )
    axes[1].set_ylim(0.40, 0.70)
    axes[1].set_ylabel("System AUC: extra delay vs propagation")
    axes[1].set_title("Repaired response and matched controls")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "recovery.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
