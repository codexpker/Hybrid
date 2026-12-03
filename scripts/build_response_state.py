"""Build the peer-constrained receiver's matched public, transfer and mechanism panels."""

import numpy as np
import pandas as pd
from build_operating_state import build, D
from build_normal_reference import fmt

OUT = D.parent / "receiver_response"


def evidence():
    cross = pd.read_csv(OUT / "cross.csv")
    group = ["mean", "precision", "cal", "against", "seed"]
    seed = (
        cross.groupby(group)[["local", "delay_hit", "control_hit", "system"]]
        .mean()
        .reset_index()
    )
    seed.to_csv(OUT / "attribution_seeds.csv", index=False)
    report = (
        seed[seed.against == "propagated"]
        .groupby(group[:3])[["local", "delay_hit", "control_hit", "system"]]
        .agg(fmt)
    )
    # Report absolute within-record changes so opposite edit signs cannot cancel.
    df = pd.read_csv(OUT / "trajectory.csv.gz")
    idx = ["record", "seed", "end", "arm", "view"]
    base = df[df.swap == "observed"].set_index(idx)
    swap = df[df.swap != "observed"].set_index(idx)
    fields = [
        "history_level",
        "ols_intercept",
        "source_or_rolling_origin",
        "state_level",
        "peer_dc",
        "prediction",
        "local",
        "system",
    ]
    assert base.index.equals(swap.index)
    diff = (
        (base[fields] - swap[fields])
        .abs()
        .groupby(["arm", "end", "view", "seed"])
        .mean()
    )
    diff.to_csv(OUT / "trajectory_intervention.csv")
    # Within-record differences on the actual (unswapped) trajectory.
    paired = (
        base.xs("violation", level="view")[fields]
        - base.xs("propagated", level="view")[fields]
    )
    paired.abs().groupby(["arm", "end", "seed"]).mean().to_csv(
        OUT / "trajectory_paired.csv"
    )
    levels = pd.read_csv(OUT / "old_plateau_trace.csv")
    keys = ["record", "seed", "end", "view"]
    a = levels[levels.swap == "observed"].set_index(keys)["level"]
    parts = []
    for name in ["legal_role", "legal_scene", "legal_intercept"]:
        v = levels[levels.swap == name].set_index(keys)["level"]
        parts.append((a - v).abs().groupby(["seed", "end", "view"]).mean().rename(name))
    pd.concat(parts, axis=1).to_csv(OUT / "old_level_intervention.csv")
    normal = pd.read_csv(OUT / "normal_cross.csv")
    normal.groupby(["mean", "precision", "source", "seed"])[
        ["mse", "q_median", "q99"]
    ].mean().to_csv(OUT / "normal_cross_seeds.csv")
    if not np.isfinite(seed[["local", "system"]]).all().all():
        raise ValueError("Non-finite controlled metrics")
    return report.reset_index()


if __name__ == "__main__":
    build(OUT, response=True)
    frame = evidence()
    with (OUT / "TABLES.md").open("a", encoding="utf8") as file:
        file.write(
            "\n## Fixed-weight attribution on excess delay versus normal propagation\n\nMean ± sample SD over three parents, after equal averaging over lag/noise cells. Hit is the affected receiver's fraction in the top system set. Each crossover uses the same endpoint and aggregation.\n\n"
            + frame.to_markdown(index=False)
            + "\n"
        )
    with (OUT / "tables.tex").open("a", encoding="utf8") as file:
        file.write(
            "\n"
            + frame.to_latex(
                index=False,
                escape=True,
                caption="Fixed-weight attribution on the delay bank",
            ).replace("±", r"$\pm$")
        )
