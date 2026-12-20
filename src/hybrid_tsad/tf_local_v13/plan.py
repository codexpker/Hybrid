from pathlib import Path

from ..tf_adaptive import plan as prior

base = prior.base
ROOT = Path("results/tf_local_v13")
SRC = Path(__file__).parent
OUT = ROOT / "release"
read, write, digest, sha = prior.read, prior.write, prior.digest, prior.sha
SEEDS = prior.SEEDS
C, D, F, L = prior.C, prior.D, "Fixed.off", "Original.11"
from ..tf_choice import plan as v12

FD, FK, AD, T, R = (
    "Flat.Direct",
    "Flat.Keep",
    "Aligned.Direct",
    "Aligned.Keep",
    "Aligned.Replay",
)
V = v12.T
STATES = [FD, FK, AD, T, R]
REF = [C, F, L, "Z0", "Fixed.11", "eo", "ej", V, "half", "Global.Pair"]
ABL = ["off", "permute", "s4", "s8", "s16", "s32", "frequency", "continuous"]
ALL = STATES + REF + ["transplant"] + ABL
EXTRA = ["skip", "support", "max_mass", "max_after", "delta_sd"]


def jobs():
    return [
        dict(seed=k, name=n, steps=1200, run=f"jobs/{k}/{n}")
        for k in SEEDS
        for n in STATES
    ]


def cfg():
    return dict(
        base="3d6d9d7faa81ecdce22770424fb7fd07552e4205",
        parent="C.Z",
        reference="Z0",
        candidate=T,
        states=STATES,
        all_scores=ALL,
        permuted=[],
        extra=EXTRA,
        jobs=jobs(),
        steps=18000,
        development=2025,
        main=[2026, 2027],
        normal=1920,
        fit=91220001,
        select=511,
        inputs=[6, 32],
        params=897,
        width=32,
        period=[1, 8, 32, 64, 128, 191],
        source_shuffle=91220013,
        ablate={"continuous": [6, 9], "frequency": [12, 28]},
        corrections="Flat or Aligned above F, original b, support f11>0",
        keep="positive reference margin shortfall / 2b, all pairs, F on sources else L",
        pref=[
            [[1, 1], [0, 2]],
            [[1, 1], [0, 2]],
            [[1, 2], [0, 0]],
            [[2, 3], [1, 0]],
            [[2, 3], [1, 1]],
        ],
        optim=["AdamW", 0.001, 0.0001, 1, "fp32", 1200],
        centering="float64 linear Q50, FP64 offline only; F,V12,candidate",
        shuffle=91220014,
        pair_sampling=dict(
            seed=91220012,
            cap=250000,
            policy="enumerate all if below cap else independent uniform draws with replacement; public ordinal from V11, same across seeds",
        ),
        public=[67, 1253722, 462, 60],
        query=[64629, 439946, 2652, 30],
        interval=[1000, 1024, 0.95],
        primary=[F, C, "Z0", V],
        threshold="SELECT Q95 strict >, tied empirical FPR <=.05",
        criteria=dict(
            M=0.02,
            retain=0.80,
            late=0.50,
            keep=0.01,
            lag=0.92,
            h=0.88,
            lag_drop=0.01,
            weak="both AUC and FPR-matched TPR above C on v13",
            real="both M seeds>C and both domains>C",
        ),
        starts=[1610000000, 1710000000],
        intervention="random cycle on supported channels per scale, fixed channel priority by width and scale",
        controlled=[
            "historical",
            "confirm",
            "new",
            "fresh",
            "v12",
            "v13",
            "old_lag",
            "new_lag",
            "fresh_lag",
            "v12_lag",
            "v13_lag",
            "ramp",
            "step",
            "shift",
        ],
        swap=["swap", "sync"],
    )


if __name__ == "__main__":
    write(SRC / "plan.json", cfg())
