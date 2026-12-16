"""Fixed contrasts, with no checkpoint or device dependencies."""

from pathlib import Path

ROOT = Path("results/lag_masked_conditional_denoising_v1")
ARMS = ("O-N", "O-G", "O-DN")
PAIRS = (("O-DN", "O-N"), ("O-DN", "O-G"), ("O-G", "O-N"))
HISTORY = (("O-DN", "Generic"), ("O-N", "Generic"), ("O-G", "Generic"))
SOURCES = (("real", 2025), ("real", 2026), ("real", 2027), ("syn", 2025))


def contrasts(data):
    return {a + "-" + b: data[a] - data[b] for a, b in PAIRS}
