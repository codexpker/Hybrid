"""Render the two fixed source configuration comparisons from full-precision metrics."""

from argparse import ArgumentParser
from pathlib import Path

from build_timeradar_history_paper import DOMAINS, LABELS, METRICS, load, num, table


PANELS = {"public_common": "Public common axis", "isolated_Z": "Isolated QUERY (frozen Z)"}
FOLDS = {"tep_smd": "TEP + SMD", "tep_hai": "TEP + HAI"}
ARMS = {"native": "Native", "history": "Full History", "history_minus_native": "History − Native"}


def build(root):
    summary = load(root / "summary.csv")
    rows = {(r["panel"], r["dataset"], r["source_fold"], r["source_budget"], r["arm"]): r
            for r in summary}
    assert len(rows) == len(summary) == 60
    parts = ["# Fixed TimeRadar source configurations", "",
             "All rows use frozen source weights and the native endpoint variance. Values are ranking metrics "
             "in original units. SMD uses an equal-weight mean over 28 separately scored machines.", "",
             "## Table 1. Source configuration within PSM and SWaT", ""]
    header = ["Dataset", "Source configuration", "Source budget", "Method", *LABELS]
    for panel, title in PANELS.items():
        body = []
        for domain in ("PSM", "SWAT"):
            for fold, name in FOLDS.items():
                for budget in ("240", "1920"):
                    for arm, label in ARMS.items():
                        result = rows[panel, domain, fold, budget, arm]
                        body.append([DOMAINS[domain], name, budget, label,
                                     *(num(result[k], arm == "history_minus_native") for k in METRICS)])
        parts.extend([f"### {title}", "", table(header, body), ""])
    parts.extend(["## Table 2. Identical TEP + HAI checkpoints across three targets", "",
                  "The long-budget Full History checkpoint is from step 1,880. The long-budget Native "
                  "checkpoint is from step 1,920. Both short-budget checkpoints are from step 240.", ""])
    for panel, title in PANELS.items():
        parts.extend([f"### {title}", ""])
        for start in (0, 2):
            head = ["Source budget", "Method"] + [f"{d} {metric}" for d in DOMAINS.values()
                                                for metric in LABELS[start:start+2]]
            body = []
            for budget in ("240", "1920"):
                for arm, label in ARMS.items():
                    cells = [num(rows[panel, domain, "tep_hai", budget, arm][k],
                                 arm == "history_minus_native")
                             for domain in DOMAINS for k in METRICS[start:start+2]]
                    body.append([budget, label, *cells])
            parts.extend([table(head, body), ""])
    ranges = load(root / "smd_range_summary.csv")
    names = {"public_endpoint": "Complete causal public endpoints", "isolated_Z": "Isolated QUERY",
             "public_outside_query": "Public endpoints outside QUERY"}
    parts.extend(["## SMD range diagnostic. Long-budget TEP + HAI", "",
                  "The complete causal public endpoint range is the parent of both diagnostic subsets. "
                  "The external common-axis panel above has a separate tail crop. AP for the two subsets "
                  "cannot be added or subtracted to recover AP on the parent range.", "",
                  table(["Range", "Points", "Positive points", "Devices with AP / total", "Native AP",
                         "History AP", "History − Native", "Paired median", "Wins / ties / losses"],
                        [[names[r["panel"]], r["points"], r["positives"],
                          r["AP_devices"]+"/"+r["total_devices"], num(r["native_AP"]), num(r["history_AP"]),
                          num(r["AP_difference"], True), num(r["median_difference"], True),
                          "/".join(r[k] for k in ("wins", "ties", "losses"))] for r in ranges]), "",
                  "[Range data for all 28 machines](smd_range_entity.csv) · "
                  "[All four metrics by device and evaluation panel](entity.csv) · "
                  "[Paired device differences](entity_pairs.csv)", ""])
    (root / "TABLES.md").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
