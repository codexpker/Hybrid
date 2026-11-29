"""Render the archived and revised F panels without touching training artifacts."""
import argparse
from pathlib import Path

from build_timeradar_history_paper import DOMAINS, LABELS, METRICS, NAMES, load, num, table


DISPLAY = NAMES | {
    "revised_history_F": "History F, decoder-only pair gradient",
    "revised_no_project_source_F": "Official-start History F, decoder-only pair gradient",
}
METHODS = (
    "history_Z","frozen_U","native_F","history_F","no_project_source_F",
    "normal_only_F","revised_history_F","revised_no_project_source_F",
)


def build(root):
    absolute = load(root/"summary.csv")
    contrasts = load(root/"difference_summary.csv")
    parts = ["# Fixed F revision", "",
             "All comparisons share the archived F QUERY axes. SMD means are over ten eligible devices.",
             "Each paired SMD difference is computed within device before aggregation.", ""]
    for domain,label in DOMAINS.items():
        rows={r["method"]:r for r in absolute if r["dataset"]==domain}
        parts.extend([f"## {label} absolute metrics", "", table(["Method",*LABELS],
            [[DISPLAY[m],*(num(rows[m][k]) for k in METRICS)] for m in METHODS if m in rows]), ""])
        by_pair={}
        for row in contrasts:
            if row["dataset"]==domain:
                by_pair.setdefault((row["method"],row["reference"]),{})[row["metric"]]=row
        parts.extend([f"### {label} paired differences", "", table(["Comparison",*LABELS,"AP W/T/L"],
            [[f"{DISPLAY[m]} − {DISPLAY[r]}",*(num(metrics[k]["mean"],True) for k in METRICS),
              "/".join(metrics["AP"][k] for k in ("wins","ties","losses"))]
             for (m,r),metrics in by_pair.items()]), ""])
    parts.extend(["The two revised rows use the same ranking-gradient restriction.",
        "No-project-source uses the official TimeRadar initialization and the original history-path state.",
        "Normal-support-only is available for PSM and SWaT.", ""])
    (root/"TABLES.md").write_text("\n".join(parts),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    build(parser.parse_args().evidence)
