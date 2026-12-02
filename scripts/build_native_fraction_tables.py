"""Rebuild the three research tables from the published full-precision CSVs."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments/native_fraction"
MET = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
DOM = ["PSM", "SWAT", "SMD"]


def main():
    m = pd.read_csv(ROOT / "seed_macro.csv")
    p = pd.read_csv(ROOT / "paired.csv")
    ex = pd.read_csv(ROOT / "external.csv")
    lines = [
        "# Native multivariate conditional density results",
        "",
        "All values use original 0–1 units. Three independently trained parents contribute to the coordinate comparison. Within each seed SMD machines receive equal weight. Device differences and their win/tie/loss counts are available in the paired files. [Seed-level results](seed_macro.csv) · [Means and sample SD](summary.csv) · [Entity results](entity.csv) · [Paired differences](paired.csv)",
        "",
    ]

    def table(df, names):
        lines.extend(
            [
                "| Method | " + " | ".join(names) + " |",
                "|---" + "|---:" * len(names) + "|",
            ]
        )
        for key, row in df.iterrows():
            lines.append(
                "| "
                + str(key)
                + " | "
                + " | ".join("NA" if pd.isna(v) else f"{v:.5f}" for v in row)
                + " |"
            )
        lines.append("")

    lines += [
        "## 1. Public common axis",
        "",
        "TimeRadar and DADA use released pretraining. TimeRCD uses its archive's FIT-statistics permission. LEFT and CATCH use normal-target learning and window-end availability. PCA fits target normal data. The level baseline uses normal statistics. The new Z arms use normal-source training; N adds target-normal training. Each score is evaluated at the same indices within a domain. Context and availability differ. CATCH averages its three archived runs on PSM. [External entity identities](external_entity.csv)",
        "",
    ]
    z = m[
        (m.panel == "public")
        & (m.cohort == "available")
        & m.arm.isin(["adaptive", "time", "fourier"])
    ]
    z = z.assign(method=z.arm + " " + z["mode"])
    ex = ex.copy()
    ex["method"] = ex.method.replace(
        {
            "official": "TimeRadar",
            "V": "Past-selected TimeRadar V",
            **{f"CATCH_{i}": "CATCH" for i in range(3)},
        }
    )
    for metric in MET:
        a = z.groupby(["method", "domain"])[metric].mean()
        b = ex.groupby(["method", "domain"])[metric].mean()
        lines += ["### " + metric.replace("_", "-"), ""]
        table(pd.concat([a, b]).unstack().reindex(columns=DOM), ["PSM", "SWaT", "SMD"])
    lines += [
        "## 2. Isolated target adaptation",
        "",
        "U uses 2,000 mixed updates. F and normal-support continuation use 240 updates. F and U start independently from the same parent. Random F has a fresh random network and seed 2025; source replay for its four coefficients remains permitted. On SMD the eligible subset has 10 machines, with 18 ineligible. PSM and SWaT each have one event.",
        "",
    ]
    for domain in DOM:
        for cohort in (
            ["available", "F_eligible"] if domain == "SMD" else ["F_eligible"]
        ):
            a = m[
                (m.arm == "adaptive")
                & (m.panel == "query")
                & (m.domain == domain)
                & (m.cohort == cohort)
            ]
            if domain == "SMD" and cohort == "available":
                a = a[a["mode"].isin(["Z", "U"])]
            lines += [
                "### "
                + domain.replace("SWAT", "SWaT")
                + " — "
                + (
                    "28 machines"
                    if domain == "SMD" and cohort == "available"
                    else "support-eligible QUERY"
                ),
                "",
            ]
            table(a.groupby("mode")[MET].mean(), MET)
    lines += [
        "## 3. Coordinates, context, precision and controlled changes",
        "",
        "The four structure/objective deletions use the matched seed-2025 full model. Coordinate comparisons use within-seed differences over three source trainings. Positive values favor the adaptive full model.",
        "",
    ]
    ap = (
        p[p.contrast.str.startswith("adaptive/Z -")]
        .groupby(["contrast", "domain"])
        .AP.mean()
        .unstack()
    )
    table(ap.reindex(columns=DOM), ["PSM ΔAP", "SWaT ΔAP", "SMD ΔAP"])
    for domain in DOM[:2]:
        a = m[
            (m.panel == "public")
            & (m.domain == domain)
            & (m.seed == 2025)
            & (m["mode"] == "Z")
            & (m.cohort == "available")
        ]
        lines += [
            "### " + domain.replace("SWAT", "SWaT") + " matched structure controls",
            "",
        ]
        table(a.set_index("arm")[MET], MET)
    lines += [
        "### Controlled-record AUC",
        "",
        "Each cell averages the width- and lag-specific AUC across fixed strata and seeds. Each record has one score per edit. The 32 successive endpoints have been averaged within that record. Paired preferences and signed differences are also retained. [Full controlled results](probe.csv)",
        "",
    ]
    probe = pd.read_csv(ROOT / "probe.csv")
    tab = probe.groupby(["positive", "control", "arm"]).AUC.mean().unstack()
    tab.index = [" / ".join(k) for k in tab.index]
    table(tab, tab.columns)
    (ROOT / "TABLES.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
