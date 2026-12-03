"""Pair forecasting and event ranking before averaging across receivers' devices."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "docs/experiments/protected_peer_state"


def domain(t):
    return t.task.where(~t.task.str.startswith("machine"), "SMD")


def main():
    t = pd.read_csv(OUT / "normal_windows.csv")
    old = pd.read_csv(
        OUT.parent / "protected_target_response/normal_entity.csv"
    ).assign(variant="ten")
    t = pd.concat([t, old], ignore_index=True)
    t["domain"] = domain(t)
    keys = ["domain", "seed", "task", "mode"]
    metrics = ["level_MAE", "level_MSE", "response_MSE", "NLL"]
    a = t.query("variant=='protected_peer'").set_index(keys)[metrics]
    out = []
    for reference in ["protected_summary", "protected_uniform", "ten", "own Z"]:
        if reference == "own Z":
            base = a.reset_index().query("mode=='Z'").drop(columns="mode")
            base = (
                a.reset_index()[keys]
                .merge(base, on=keys[:-1], validate="many_to_one")
                .set_index(keys)[metrics]
            )
        else:
            base = t[t.variant == reference].set_index(keys)[metrics]
        idx = a.index.intersection(base.index)
        d = (a.loc[idx] - base.loc[idx]).reset_index()
        d["reference"] = reference
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d.to_csv(OUT / "normal_paired_entity.csv", index=False)
    g = d.groupby(["domain", "reference", "mode", "task"])[metrics].mean().reset_index()
    num = g.groupby(["domain", "reference", "mode"])
    summary = num[metrics].mean()
    summary["devices"] = num.task.nunique()
    for k in metrics:
        summary[k + "_fewer"] = num[k].agg(lambda v: (v < 0).sum())
    summary.to_csv(OUT / "normal_paired_summary.csv")
    context = pd.concat(
        [pd.read_csv(f) for f in sorted(OUT.glob("context_20*.csv.gz"))],
        ignore_index=True,
    )
    assert len(context[["seed", "task"]].drop_duplicates()) == 90
    cx = ["task", "seed", "mode", "sensors", "group", "coverage"]
    measures = ["level_mae", "level_mse", "response_mse", "system_nll"]
    ca = context.query("arm=='peer'").set_index(cx)
    cb = context.query("arm=='summary'").set_index(cx).reindex(ca.index)
    assert ca.points.equals(cb.points)
    cf = (ca[measures] - cb[measures]).assign(points=ca.points).reset_index()
    cf["domain"] = domain(cf)
    cg = cf.groupby(["domain", "mode", "sensors", "group", "coverage"])
    cg[measures].mean().assign(
        devices=cg.task.nunique(), mean_points_per_seed=cg.points.sum() / 3
    ).to_csv(OUT / "context_summary.csv")
    r = pd.read_csv(OUT / "paired_ranks.csv.gz")
    r["domain"] = domain(r)
    rg = r.groupby(["domain", "mode", "reference", "group", "coverage"])
    desc = rg[
        ["score_delta", "rank_delta", "rank_down", "equal_event_rank_delta"]
    ].mean()
    desc["devices"] = rg.task.nunique()
    desc["mean_points_per_seed"] = rg.points.sum() / 3
    desc.to_csv(OUT / "paired_rank_summary.csv")
    p = pd.read_csv(OUT / "paired_entity.csv.gz").query(
        "domain=='SMD' and cohort=='all'"
    )
    n = g.query(
        "domain=='SMD' and reference=='protected_summary' and mode in ['Z','replay']"
    )
    ranks = r.query(
        "domain=='SMD' and reference=='matched summary' and group=='event' and coverage=='all'"
    )
    concordance = []
    fig, axs = plt.subplots(1, 3, figsize=(11.8, 4.5), layout="constrained")
    names = sorted(p.task.unique(), key=lambda x: tuple(map(int, x.split("-")[1:])))
    for j, mode in enumerate(("Z", "replay")):
        s = (
            p[p.name == f"receiver peer {mode} minus four-coordinate summary {mode}"]
            .groupby("task")
            .AP.mean()
        )
        nr = n[n["mode"] == mode].set_index("task").level_MSE
        rr = ranks[ranks["mode"] == mode].groupby("task").equal_event_rank_delta.mean()
        same = pd.concat(
            [s.rename("AP"), nr.rename("level_MSE"), rr.rename("event_rank")], axis=1
        ).dropna()
        assert len(same) == 28
        concordance.append(
            dict(
                mode=mode,
                devices=len(same),
                lower_level_mse=int((same.level_MSE < 0).sum()),
                higher_AP=int((same.AP > 0).sum()),
                both=int(((same.level_MSE < 0) & (same.AP > 0)).sum()),
                lower_level_and_lower_AP=int(
                    ((same.level_MSE < 0) & (same.AP < 0)).sum()
                ),
                spearman_error_gain_AP=(-same.level_MSE).corr(
                    same.AP, method="spearman"
                ),
            )
        )
        for ax, val in zip(axs, (nr, s, rr)):
            ax.plot(
                np.arange(len(names)) + j * 0.18,
                val.reindex(names),
                "o",
                ms=4,
                alpha=0.8,
                label=("Frozen Z", "Ordinary replay U")[j],
                color=("#26648e", "#b45c30")[j],
            )
    for ax, title in zip(
        axs,
        (
            "Normal SELECT level MSE",
            "Isolated QUERY AP",
            "Event rank against clean scores",
        ),
    ):
        ax.axhline(0, color="#555", lw=0.7)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(0, 28, 3), [s[8:] for s in names[::3]], rotation=50)
        ax.set_xlabel("SMD device")
        ax.grid(axis="y", alpha=0.2)
    axs[0].set_ylabel("Receiver-conditioned peer minus summary")
    axs[1].legend(frameon=False)
    fig.savefig(OUT / "device_evidence.png", dpi=175)
    plt.close(fig)
    pd.DataFrame(concordance).to_csv(OUT / "device_concordance.csv", index=False)


if __name__ == "__main__":
    main()
