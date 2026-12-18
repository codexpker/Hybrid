"""Seed-specific assets and immutable registration."""

from pathlib import Path
import time
from ..tf_multiscale.model import ROOT as V3, read, digest
from ..lag_masked.data import write

ROOT = Path("results/tf_pool_1218_v6")
PLAN = Path(__file__).with_name("plan.json")
CFG = read(PLAN)
YEARS = (2025, 2026, 2027)


def folder(seed):
    assert seed in YEARS
    return ROOT / str(seed)


def register(seed):
    root = folder(seed)
    root.mkdir(exist_ok=True, parents=True)
    p = root / "registration.json"
    assert not p.exists()
    write(p, dict(seed=seed, config=CFG, started=time.time()))


def check(seed):
    p = folder(seed) / "registration.json"
    d = read(p)
    assert d["config"] == CFG and d["seed"] == seed
    return digest(p)


def base(seed):
    return V3 if seed == 2025 else folder(seed)


def verify_v3():
    for k in (
        "plan.json",
        "seal.json",
        "frozen.json",
        "verified.json",
        "identity.json",
    ):
        if k in CFG["v3"]:
            assert digest(V3 / k) == CFG["v3"][k]
    assert read(V3 / "verified.json")["seal"] == digest(V3 / "seal.json")
    assert read(V3 / "seal.json")["stamp"] == digest(V3 / "frozen.json")
    for k, v in read(V3 / "frozen.json")["sha"].items():
        assert digest(V3 / k / "final.pt") == v
