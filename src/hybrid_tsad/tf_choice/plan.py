from pathlib import Path
from ..tf_adaptive import plan as prior

base = prior.base
ROOT = Path("results/tf_choice_v12")
SRC = Path(__file__).parent
OUT = ROOT / "release"
read, write, digest, sha = prior.read, prior.write, prior.digest, prior.sha
SEEDS = prior.SEEDS
C, D, F, L = prior.C, prior.D, "Fixed.off", "Original.11"
GD, GP, CD, T = "Global.Direct", "Global.Pair", "Context.Direct", "Context.Pair"
STATES = [GD, GP, CD, T]
REF = [C, F, L, "Z0", D, "Adaptive.11", "Fixed.11", "eo", "ej"]
ALL = STATES + REF + ["half", "constant", "continuous", "frequency"]
Q = ["q." + r for r in STATES]
EXTRA = Q + ["gap", "impact", "live"]


def jobs():
    return [
        dict(seed=k, name=n, steps=1200, run=f"jobs/{k}/{n}")
        for k in SEEDS
        for n in STATES
    ]


def cfg():
    return dict(
        base="a7122cfab8bc7dafd8c2dfcde8c6f7d2ae1e49f3",
        parent="C.Z",
        reference="Z0",
        candidate=T,
        states=STATES,
        all_scores=ALL,
        permuted=["shuffle"],
        extra=EXTRA,
        jobs=jobs(),
        steps=14400,
        development=2025,
        main=[2026, 2027],
        normal=1920,
        fit=91220001,
        select=511,
        context=[[6, 28], [34, 56]],
        ablate={"continuous": [0, 3], "frequency": [6, 22]},
        pref=[
            [[1, 1], [0, 2]],
            [[1, 1], [0, 2]],
            [[1, 2], [0, 0]],
            [[2, 3], [1, 0]],
            [[2, 3], [1, 1]],
        ],
        optim=["AdamW", 0.001, 0.0001, 1, "fp32", 1200],
        centering="float64 linear Q50, freeze as FP32; F,L,h",
        shuffle=91220004,
        pair_sampling=dict(
            seed=91220012,
            cap=250000,
            policy="enumerate all if below cap else independent uniform draws with replacement; public ordinal from V11, same across seeds",
        ),
        public=[67, 1253722, 462, 48],
        query=[64629, 439946, 2652, 24],
        interval=[1000, 1024, 0.95],
        primary=[GP, CD, "half", C, "Z0", F, L],
        threshold="SELECT Q95 strict >, tied empirical FPR <=.05",
        criteria=dict(
            M=0.02,
            keep=0.01,
            lag=0.92,
            h=0.88,
            lag_drop=0.01,
            weak="both AUC and FPR-matched TPR above C on v12",
            real="both M seeds>C and both domains>C",
        ),
        controlled=[
            "historical",
            "confirm",
            "new",
            "fresh",
            "v12",
            "old_lag",
            "new_lag",
            "fresh_lag",
            "v12_lag",
            "ramp",
            "step",
            "shift",
        ],
        swap=["swap", "sync", "fixed_gate"],
    )


if __name__ == "__main__":
    write(SRC / "plan.json", cfg())
