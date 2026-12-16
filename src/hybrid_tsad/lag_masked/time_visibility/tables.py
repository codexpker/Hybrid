"""Aggregate by record, file, seed, then across seeds."""

from ..balanced_interaction.tables import (
    load,
    models,
    aggregate_risks,
    rank_counts,
    events,
    event_summary,
    PANEL,
    check,
)

ARMS = ("Normal", "Frozen", "Reverse", "Candidate")
PAIR = (
    ("Frozen", "Normal"),
    ("Candidate", "Frozen"),
    ("Candidate", "Normal"),
    ("Reverse", "Normal"),
    ("Candidate", "Reverse"),
)
HISTORY = (
    ("Candidate", "Generic"),
    ("Candidate", "Base"),
    ("Frozen", "Generic"),
    ("Normal", "Generic"),
)


def evaluate(root, pairs=PAIR, history=HISTORY, arm_count=len(ARMS)):
    metrics = load(root, "metrics")
    frames = models(metrics, load(root, "references"), pairs, history, arm_count)
    frames.update(aggregate_risks(load(root, "levels"), pairs))
    frames["events"] = rank_counts(
        events(load(root, "events_seed"), load(root, "rank_parts"), pairs), metrics
    )
    summary, chosen = event_summary(frames["events"])
    frames.update(event_summary=summary, cases=chosen)
    pv = frames["paired"].merge(
        summary[summary.duration.eq("all")],
        on=PANEL + ["comparison"],
        validate="one_to_one",
    )
    assert len(pv) == 6 * len(pairs)
    check(pv.AP, pv.macro_AP_change)
    rv = frames["reading"].merge(
        summary[summary.duration.eq("all")],
        on=PANEL + ["comparison"],
        validate="one_to_one",
    )
    check(rv.read_AP, rv.macro_read_change)
    for name, df in frames.items():
        df.to_csv(root / (name + ".csv"), index=False, lineterminator="\n")
    return frames


if __name__ == "__main__":
    import sys
    from pathlib import Path

    evaluate(Path(sys.argv[1]))
