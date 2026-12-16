"""Extra-label diagnostic, same optimizer and gradients as ordinary U."""

import sys

from ..dn_read_adapt.training import run
from .schedule import ROOT, sealed

EXPECTED = {
    "PSM": "6bd2467772d77ee1a6fdc5dab96b7a1eb6793cd59721462fd6e35f130520a314",
    "SMD": "6005b7bc808316aadbf4f8093615952a87983439806da1d24dcbf5445e0d938b",
}

if __name__ == "__main__":
    seed, domain = int(sys.argv[1]), sys.argv[2]
    assert seed in (2025, 2026, 2027)
    pool, meta = sealed(domain)
    assert meta["target_plan"] == EXPECTED[domain]
    run(seed, domain, reference=(pool, meta, ROOT))
