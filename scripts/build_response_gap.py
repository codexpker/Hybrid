"""Rebuild sealed ranking attribution and the three experiment tables."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from build_operating_state import build
from build_coherent_state import distribution
from build_normal_reference import MET

D = Path(__file__).resolve().parents[1] / "docs/experiments/receiver_response_gap"


def gap():
    f = pd.read_csv(D / "same_weight_effects.csv")
    f["domain"] = f.task.where(~f.task.str.startswith("machine-"), "SMD")
    p = f.query("panel=='public' and group=='event_points'")
    assert len(p) == 90 and not p.duplicated(["task", "seed"]).any()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    colors = ["#185577", "#ae501b", "#5a7654"]
    for i, (dom, col) in enumerate(zip(["PSM", "SWAT", "SMD"], colors)):
        g = p[p.domain == dom]
        groups = ["AP_base", "AP_fixed", "AP_full"]
        vals = g.groupby("seed")[groups].mean()
        ax[0].plot(
            range(3),
            vals.mean(),
            marker="o",
            label=dom.replace("SWAT", "SWaT"),
            color=col,
        )
        for val in vals.to_numpy():
            ax[0].plot(range(3), val, alpha=0.26, color=col, lw=1)
        h = f[
            (f.group == "event")
            & (f.domain == dom)
            & f.complete.eq(True)
            & (f.panel == "public")
        ]
        h = h.groupby(["task", "start", "stop"]).rank_change.mean().sort_values()
        ax[1].plot(h, np.arange(1, len(h) + 1) / len(h), color=col)
        n = (
            f[(f.group == "normal_points") & (f.domain == dom)]
            .groupby("task")
            .normal_tail_shift.mean()
        )
        ax[2].scatter(
            np.full(len(n), i) + np.linspace(-0.09, 0.09, len(n)),
            n,
            color=col,
            s=16,
            alpha=0.8,
        )
    ax[0].set(
        xticks=range(3),
        xticklabels=["Own", "Peer, old set", "Peer, new set"],
        ylabel="Public AP",
        title="Same parent and precision",
    )
    ax[0].legend(fontsize=8)
    ax[1].axvline(0, color="gray", lw=0.8)
    ax[1].set(
        xlabel="Mean percentile-rank change",
        ylabel="Fraction of complete events",
        title="System events, equal within panel",
    )
    ax[2].axhline(0, color="gray", lw=0.8)
    ax[2].set(
        xticks=range(3),
        xticklabels=["PSM", "SWaT", "SMD"],
        ylabel="Normal P99 score change",
        title="One point per device",
    )
    fig.savefig(D / "detection_gap.png", dpi=170)
    plt.close(fig)


def tables():
    build(D, envelope=True)
    pairs = pd.read_csv(D / "paired_entities.csv").query("domain=='SMD'")
    dev = (
        pairs.groupby(["panel", "cohort", "task", "contrast"])[MET]
        .mean()
        .reset_index()
        .assign(seed="seed-mean")
    )
    distribution(pd.concat([pairs, dev], ignore_index=True)).to_csv(
        D / "device_distribution.csv", index=False
    )
    prior = pd.read_csv(D.parent / "receiver_increment/entity.csv").query(
        "variant=='increment_full'"
    )
    revised = pd.read_csv(D / "entity.csv").query("variant=='envelope_full'")
    keys = ["task", "seed", "panel", "name", "init", "start", "stop", "positives"]
    matched = revised.merge(
        prior, on=keys, suffixes=("", "_prior"), validate="one_to_one"
    )
    assert len(matched) == len(prior) == len(revised)
    matched[MET] = (
        matched[MET].to_numpy() - matched[[k + "_prior" for k in MET]].to_numpy()
    )
    matched["domain"] = matched.task.where(
        ~matched.task.str.startswith("machine-"), "SMD"
    )
    matched[keys + ["domain"] + MET].to_csv(D / "paired_versions.csv", index=False)
    elig = set(matched.loc[matched.name == "F", "task"])
    smd = sorted(t for t in set(matched.task) if t.startswith("machine-"))
    assert len(smd) == 28 and len(elig.intersection(smd)) == 10
    pd.DataFrame(
        {
            "task": smd,
            "F": ["available" if t in elig else "NA: support ineligible" for t in smd],
        }
    ).to_csv(D / "support_eligibility.csv", index=False)
    banks = []
    for key, path in [("archived", D), ("new_draws", D / "independent")]:
        z = pd.read_csv(path / "probe.csv")
        z = (
            z.query("end==191 and readout=='deployed'")
            .groupby(["bank", "arm", "contrast", "seed", "unit"])
            .auc.mean()
            .reset_index()
        )
        banks.append(z.assign(records=key))
    raw = pd.concat(banks)
    raw.to_csv(D / "probe_seeds.csv", index=False)
    table = (
        raw.groupby(["records", "bank", "arm", "contrast", "unit"])
        .auc.agg(["mean", "std", "count"])
        .reset_index()
    )
    table.to_csv(D / "controlled_banks.csv", index=False)
    selected = table.query(
        "unit=='system' and contrast in ['delay-propagated','weak-clean','violation-propagated']"
    )
    with (D / "TABLES.md").open("a", encoding="utf8") as dst:
        dst.write(
            "\n## Fixed and independently generated records\n\n"
            + selected.to_markdown(index=False, floatfmt=".5f")
            + "\n"
        )
    with (D / "tables.tex").open("a", encoding="utf8") as dst:
        dst.write(selected.to_latex(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    gap()
    if "--gap-only" not in sys.argv:
        tables()
