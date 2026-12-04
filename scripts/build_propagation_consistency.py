"""Rebuild common-axis attribution and revision tables from sealed endpoint metrics."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/experiments/propagation_consistency"
METRICS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]


def write(t, name):
    t.to_csv(OUT / (name + ".csv"), index=False)
    u = t.copy()
    if "domain" in u:
        u.domain = u.domain.replace({"SWAT": "SWaT"})
    (OUT / (name + ".md")).write_text(
        u.to_markdown(index=False, floatfmt=".5f") + "\n", encoding="utf-8"
    )
    (OUT / (name + ".tex")).write_text(
        u.to_latex(index=False, float_format="%.5f", escape=True), encoding="utf-8"
    )


def summarize(t, groups):
    # Machines macro-average within each seed before calculating sample SD.
    t = t.copy()
    t["domain"] = t.task.where(~t.task.str.startswith("machine"), "SMD")
    seed = t.groupby(groups + ["domain", "seed"])[METRICS].mean().reset_index()
    means = seed.groupby(groups + ["domain"])[METRICS].mean()
    sd = seed.groupby(groups + ["domain"])[METRICS].std(ddof=1).add_suffix("_sd")
    counts = t.groupby(groups + ["domain"]).agg(
        entities=("task", "nunique"), seeds=("seed", "nunique")
    )
    return means.join(sd).join(counts).reset_index()


def main():
    for raw, name in (
        ("attribution_entity.csv", "attribution"),
        ("candidate_entity.csv", "revision"),
    ):
        t = pd.read_csv(OUT / raw)
        assert not t.duplicated(["task", "seed", "panel", "name"]).any()
        assert t.check.max() < 1e-10
        assert t.task.nunique() == 30
        assert set(t.seed) == {2025, 2026, 2027}
        write(summarize(t, ["panel", "name"]), name)
    aa = pd.read_csv(OUT / "attribution_entity.csv").query(
        "panel=='public' and name=='exact_parent_nll'"
    )
    bb = pd.read_csv(OUT / "candidate_entity.csv").query(
        "panel=='public' and name=='candidate_direction'"
    )
    axes = aa.merge(
        bb, on=["task", "seed"], suffixes=("_a", "_b"), validate="one_to_one"
    )
    assert len(axes) == 90
    assert (axes.start_a == axes.start_b).all() and (axes.stop_a == axes.stop_b).all()
    # Reuse external references only when the public endpoints match their archived common axis.
    revised = pd.read_csv(OUT / "revision.csv").query("panel=='public'").copy()
    revised["training"] = "TEP+HAI normal, target scaler only"
    revised["availability"] = "end of current eight-point block"
    refs = pd.read_csv(
        ROOT / "docs/experiments/structured_innovation/table1_public.csv"
    )
    refs = refs[~refs.model.isin(["Structured innovation"])].copy()
    refs = refs.rename(
        columns={"model": "name", "rights": "training", "availability": "availability"}
    )
    revised = revised.drop(columns="panel")
    write(
        pd.concat([revised, refs], ignore_index=True, sort=False), "public_comparison"
    )
    a = pd.read_csv(OUT / "attribution_entity.csv")
    b = pd.read_csv(OUT / "candidate_entity.csv")
    # Only compare exact matching endpoints; original public axes may have a different warmup.
    refs = a[
        a.name.isin(
            ["exact_parent_nll", "exact_parent_direction", "complete_direction"]
        )
    ].copy()
    refrows = []
    for name in refs.name.unique():
        m = b[b.name == "candidate_direction"].merge(
            refs[refs.name == name],
            on=["task", "seed", "panel"],
            suffixes=("_candidate", "_ref"),
            validate="one_to_one",
        )
        assert (m.stop_candidate == m.stop_ref).all()
        if not (m.start_candidate == m.start_ref).all():
            # New fixed 144 footprint is checked in the additional paired bank.
            continue
        for metric in METRICS:
            m[metric] = m[metric + "_candidate"] - m[metric + "_ref"]
        m["contrast"] = "candidate minus " + name
        refrows.append(m)
    if refrows:
        write(summarize(pd.concat(refrows), ["panel", "contrast"]), "paired")
    c = pd.read_csv(OUT / "mechanism_entity.csv")
    keys = ["bank", "tag", "stat", "contrast"]
    by_seed = c.groupby(keys + ["seed"]).auc.mean()
    write(by_seed.groupby(keys).agg(["mean", "std"]).reset_index(), "mechanism")
    write(
        c.groupby(keys + ["lag", "noise"]).auc.agg(["mean", "std"]).reset_index(),
        "mechanism_strata",
    )
    # These three controls are all re-scored or sliced on the candidate's actual axis.
    cc = []
    for reference in (
        "parent_readout_direction",
        "parent_readout_nll",
        "previous_direction",
    ):
        left = b[b.name == "candidate_direction"]
        right = b[b.name == reference]
        m = left.merge(
            right,
            on=["task", "seed", "panel", "start", "stop", "positives"],
            suffixes=("_candidate", "_ref"),
            validate="one_to_one",
        )
        assert len(m) == 180
        for metric in METRICS:
            m[metric] = m[metric + "_candidate"] - m[metric + "_ref"]
        m["contrast"] = "candidate minus " + reference
        cc.append(m)
    write(summarize(pd.concat(cc), ["panel", "contrast"]), "candidate_paired")
    s = b[b.panel == "public"].copy()
    vals = s.pivot(index=["task", "seed"], columns="name", values="AP").reset_index()
    vals = vals[vals.task.str.startswith("machine")]
    vals["difference"] = vals.candidate_direction - vals.parent_readout_direction
    write(vals, "smd_paired")
    d = vals.groupby("task").difference.mean()
    write(
        pd.DataFrame(
            [
                dict(
                    n=len(d),
                    wins=int((d > 0).sum()),
                    losses=int((d < 0).sum()),
                    median=d.median(),
                    mean=d.mean(),
                )
            ]
        ),
        "smd_spread",
    )


if __name__ == "__main__":
    main()
