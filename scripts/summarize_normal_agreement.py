"""Independently verify measured contrasts and summarize the fixed mechanism panel."""

import csv
import sys
from pathlib import Path
from statistics import mean


def read(root, name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))


def auc(pos, neg):
    return sum((x > y) + 0.5 * (x == y) for x in pos for y in neg) / (len(pos) * len(neg))


def build(root):
    pts = read(root, "points.csv")
    contrast = read(root, "comparisons.csv")
    assert len(pts) == 1008 and len({r["seed"] for r in pts}) == 144
    assert len({(r["seed"], r["case"]) for r in pts}) == 1008
    verify = 0.0
    for r in contrast:

        def vals(case):
            return [
                float(x[r["method"]])
                for x in pts
                if (x["width"], x["lag"], x["case"]) == (r["width"], r["lag"], case)
            ]

        pos, neg = vals(r["positive"]), vals(r["reference"])
        assert len(pos) == len(neg) == 24
        verify = max(verify, abs(auc(pos, neg) - float(r["AUC"])))
    assert verify < 1e-12
    alignment = read(root, "alignment.csv")
    aligned_points = read(root, "alignment_points.csv")
    assert len(aligned_points) == len(pts)
    for r in alignment:

        def vals(case):
            return [
                float(x[r["alignment"]])
                for x in aligned_points
                if (x["width"], x["lag"], x["case"]) == (r["width"], r["lag"], case)
            ]

        assert abs(auc(vals(r["a"]), vals(r["b"])) - float(r["AUC"])) < 1e-12

    lines = [
        "# Frozen-weight mechanism comparisons",
        "",
        "AUC ranges below span the six prespecified width × generating-delay cells. Each cell compares 24 paired records. The AUC uses all positive–reference combinations. Paired wins and mean score differences appear separately in [comparisons.csv](comparisons.csv).",
        "",
        "| Positive | Reference | Local inverse-TF | Past conditional innovation | Archived 369 head | Conditional joint |",
        "|---|---|---:|---:|---:|---:|",
    ]

    def fmt(values):
        return (
            f"{min(values):.4f}"
            if min(values) == max(values)
            else f"{min(values):.4f}–{max(values):.4f}"
        )

    for a, b in dict.fromkeys((x["positive"], x["reference"]) for x in contrast):
        vals = [
            fmt(
                [
                    float(r["AUC"])
                    for r in contrast
                    if (r["positive"], r["reference"], r["method"]) == (a, b, key)
                ]
            )
            for key in ("tf", "relation", "head369", "joint")
        ]
        lines.append("| " + " | ".join([a, b, *vals]) + " |")
    lines += [
        "",
        "## Independent normal observations",
        "",
        "The future 32-point block follows the fitting half and both validation quarters. SSE is pooled over admitted receiver presentations only. Risks average windows within the indicated domain. HAI check windows are separated within the same normal SELECT file.",
        "",
        "| Domain | Windows | Admitted / available | Positive future gain / admitted | Future SSE reduction vs own AR | Marginal MSE | Aligned conditional MSE | Rolled TF MSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom in ["TEP", "HAI"]:
        s = [r for r in read(root, "source.csv") if r["domain"] == dom and r["role"] == "check"]

        def total(k):
            return sum(float(r[k]) for r in s)

        lines.append(
            f"| {dom} | {len(s)} | {total('admitted'):.0f}/{total('channels'):.0f} | {total('improved_receivers'):.0f}/{total('admitted'):.0f} | {1-total('cross_SSE')/total('own_SSE'):.2%} | {total('marginal_MSE')/len(s):.4f} | {total('aligned_MSE')/len(s):.4f} | {total('permuted_MSE')/len(s):.4f} |"
        )
    lines += [
        "",
        "## Lag-8 development-bank reversal",
        "",
        "Means over the 16 archived records per width. Oracle change is the RMS change of the generating residual on the terminal 16 points, averaged over known followers. The head column is the old learned local response on the selected true edges.",
        "",
        "| Width | Edit | Oracle residual change | Signed standardized deviation | Old local response |",
        "|---|---|---:|---:|---:|",
    ]
    old = read(root, "old_lag8.csv")
    for c in ("25", "31"):
        for case in ("clean", "cross_shift", "common_shift", "energy_common"):
            s = [r for r in old if r["width"] == c and r["case"] == case]
            lines.append(
                "| "
                + " | ".join(
                    [c, case]
                    + [
                        f"{mean(float(r[k]) for r in s):.5f}"
                        for k in ("oracle_delta_rms", "mean_d", "head")
                    ]
                )
                + " |"
            )
    lines += [
        "",
        "## Frozen alignment intervention",
        "",
        "Post-hoc application of the source diagnostic to the already scored simulated records. Both time-frequency coordinates are cyclically reassigned to the next channel together at every time point. All other features, fitted parameters and aggregation remain fixed.",
        "",
        "| Positive | Reference | Aligned AUC | Rolled AUC | Aligned minus rolled, paired by cell |",
        "|---|---|---:|---:|---:|",
    ]
    for a, b in dict.fromkeys((x["a"], x["b"]) for x in alignment):
        q = {
            k: [float(r["AUC"]) for r in alignment if (r["a"], r["b"], r["alignment"]) == (a, b, k)]
            for k in ("aligned", "misaligned")
        }
        lines.append(
            "| "
            + " | ".join(
                [
                    a,
                    b,
                    fmt(q["aligned"]),
                    fmt(q["misaligned"]),
                    fmt([x - y for x, y in zip(q["aligned"], q["misaligned"])]),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "[Comparison cells](comparisons.csv) · [Generating-equation checks and scores](points.csv) · [Normal source windows and edge admission](source.csv) · [Alignment cells](alignment.csv)",
        "",
    ]
    (root / "TABLES.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"{len(contrast)} four-method AUC rows verified, max error {verify:g}; {len(alignment)} alignment rows verified."
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
