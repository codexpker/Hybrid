"""Build all manuscript tables from published endpoint-level CSV, using stdlib only."""

import argparse
import csv
import statistics
from pathlib import Path

METRICS = ("AP", "ROC_AUC", "VUS_PR", "VUS_ROC")
CONTRASTS = {
    "public": [
        ("Z", "V"),
        ("Z", "native_Z"),
        ("Z", "edge_Z"),
        ("Z", "original_Z"),
        ("Z", "official"),
        ("Z", "LEFT"),
        ("Z", "no_cross"),
        ("Z", "no_history_order_Z"),
    ],
    "query": [
        ("Z", "V"),
        ("U", "Z"),
        ("F", "Z"),
        ("F", "U"),
        ("F", "normal"),
        ("F", "no_project_F"),
        ("Z", "native_Z"),
        ("U", "native_U"),
        ("F", "native_F"),
        ("U", "edge_U"),
        ("F", "edge_F"),
    ],
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def build(directory):
    rows = read(directory / "entity.csv")
    eligible = {
        r["task"] for r in read(directory / "support.csv") if r["eligible"].lower() == "true"
    }
    machines = sorted({r["task"] for r in rows if r["task"].startswith("machine-")})
    assert len(machines) == 28 and len(set(machines) & eligible) == 10
    by = {(r["task"], r["panel"], r["method"]): r for r in rows}
    assert len(by) == len(rows)
    macro = []
    detail = []
    paired = []
    for cohort, members in [
        ("PSM", ["PSM"]),
        ("SWAT", ["SWAT"]),
        ("SMD28", machines),
        ("SMD10", sorted(set(machines) & eligible)),
    ]:
        for panel in ("public", "query"):
            if cohort == "SMD10" and panel == "public":
                continue
            methods = {k[2] for k in by if k[0] in members and k[1] == panel}
            for method in sorted(methods):
                subset = [by[d, panel, method] for d in members if (d, panel, method) in by]
                if len(subset) != len(members):
                    # Ineligible F has a separate cohort. External availability is explicit.
                    continue
                macro.append(
                    dict(
                        cohort=cohort,
                        panel=panel,
                        method=method,
                        n=len(subset),
                        **{m: statistics.mean(float(r[m]) for r in subset) for m in METRICS},
                    )
                )
            for left, right in CONTRASTS[panel]:
                if not all((d, panel, left) in by and (d, panel, right) in by for d in members):
                    continue
                pairs = []
                for d in members:
                    a, b = by[d, panel, left], by[d, panel, right]
                    assert (a["start"], a["stop"], a["positives"]) == (
                        b["start"],
                        b["stop"],
                        b["positives"],
                    )
                    r = dict(
                        cohort=cohort,
                        task=d,
                        panel=panel,
                        left=left,
                        right=right,
                        **{m: float(a[m]) - float(b[m]) for m in METRICS},
                    )
                    pairs.append(r)
                    detail.append(r)
                for m in METRICS:
                    v = [r[m] for r in pairs]
                    paired.append(
                        dict(
                            cohort=cohort,
                            panel=panel,
                            left=left,
                            right=right,
                            metric=m,
                            n=len(v),
                            mean=statistics.mean(v),
                            median=statistics.median(v),
                            device_SD=statistics.stdev(v) if len(v) > 1 else "",
                            win=sum(x > 0 for x in v),
                            tie=sum(x == 0 for x in v),
                            loss=sum(x < 0 for x in v),
                        )
                    )
    write(directory / "macro.csv", macro)
    write(directory / "entity_pairs.csv", detail)
    write(directory / "paired.csv", paired)
    lines = [
        "# Frozen local-evidence detector results",
        "",
        "Raw metric units. Each SMD machine has equal weight. Public rows use the external common axis. All target updates use the isolated QUERY suffix. CATCH reports the external seed mean and sample standard deviation for three archived runs. Unavailable cells are NA. The source and adaptation experiments use one development seed.",
        "",
    ]
    panels = [
        (
            "public",
            "Public detection",
            [
                ("Z", "TimeRadar with learned local evidence, frozen"),
                ("native_Z", "Source-matched native TimeRadar"),
                ("edge_Z", "Past-selected fixed relationship score"),
                ("original_Z", "Current-error-selected fixed relationship score"),
                ("official", "Official TimeRadar variance"),
                ("LEFT", "LEFT"),
                ("DADA", "DADA"),
                ("TimeRCD", "TimeRCD"),
                ("CATCH", "CATCH"),
                ("PCA", "PCA"),
                ("Level deviation", "Level deviation"),
            ],
        ),
        (
            "query",
            "Target learning and source initialization",
            [
                ("Z", "Local evidence, frozen"),
                ("U", "Mixed unlabeled adaptation"),
                ("F", "Single-event adaptation"),
                ("normal", "Normal support continuation"),
                ("no_project_F", "Single-event adaptation without project training"),
                ("native_Z", "Native frozen"),
                ("native_U", "Native replay adaptation"),
                ("native_F", "Native single-event adaptation"),
                ("edge_Z", "Preceding fixed score, frozen"),
                ("edge_U", "Preceding fixed score, mixed adaptation"),
                ("edge_F", "Preceding fixed score, single event"),
            ],
        ),
        (
            "public",
            "Same-weight detection and inference interventions",
            [
                ("Z", "Complete learned score"),
                ("V", "Disagreement alone"),
                ("no_cross", "Suppress incoming cross-edge evidence"),
                ("no_history_order_Z", "Suppress history order offset"),
            ],
        ),
    ]
    for panel, title, methods in panels:
        lines += ["## " + title, ""]
        for m in METRICS:
            groups = ["PSM", "SWAT", "SMD28"] + (["SMD10"] if panel == "query" else [])
            lines += [
                "### " + m,
                "",
                "| Method | " + " | ".join(groups) + " |",
                "|" + " --- |" * (len(groups) + 1),
            ]
            idx = {(r["cohort"], r["method"]): r[m] for r in macro if r["panel"] == panel}
            for method, label in methods:
                cells = []
                for group in groups:
                    if method == "CATCH":
                        values = [
                            idx[group, key]
                            for key in ("CATCH_0", "CATCH_1", "CATCH_2")
                            if (group, key) in idx
                        ]
                        cells.append(
                            f"{statistics.mean(values):.6f} ± {statistics.stdev(values):.6f}"
                            if len(values) == 3
                            else "NA"
                        )
                    else:
                        cells.append(f"{idx[group,method]:.6f}" if (group, method) in idx else "NA")
                lines.append("| " + label + " | " + " | ".join(cells) + " |")
            lines += [""]
    lines += [
        "[Per-machine contrasts and signs](paired.csv) · [Individual scores, axes and bank identities](entity.csv) · [Simulation against clean and matched edits](probe_summary.csv)",
        "",
    ]

    (directory / "TABLES.md").write_text("\n".join(lines), encoding="utf-8")
    return macro, paired


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    build(p.parse_args().directory)
