"""No model or data loading here. Rebuild offline on the public tables."""

from pathlib import Path

ROOT = Path("results/lag_masked_visibility_generic_v1")
ARMS = ("M-N", "O-N", "M-G", "O-G")
PAIRS = (("M-G", "M-N"), ("O-G", "O-N"), ("O-G", "M-G"), ("O-N", "M-N"), ("O-G", "M-N"))
HISTORY = tuple((a, "Generic") for a in ARMS)
SEEDS = (2025, 2026, 2027)
SOURCES = [("real", seed) for seed in SEEDS] + [("syn", 2025)]


def contrasts(scores):
    change = {a + "-" + b: scores[a] - scores[b] for a, b in PAIRS}
    change["I"] = change["O-G-O-N"] - change["M-G-M-N"]
    return change
