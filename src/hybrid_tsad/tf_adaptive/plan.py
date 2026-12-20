from pathlib import Path
from itertools import product
from ..tf_five import plan as base

read, write, sha, digest = base.read, base.write, base.sha, base.digest
ROOT = Path("results/tf_adaptive_v11")
OUT = ROOT / "release"
SRC = Path(__file__).parent
SEEDS = base.SEEDS
ROWS = ["Original", "Fixed", "Global", "Adaptive"]
COLS = ["off", "00", "10", "01", "11"]
STATES = [a + "." + b for a, b in product(ROWS, COLS)]
C, D, T = "Original.off", "Original.00", "Adaptive.11"
REG = ["frequency", "continuous", "errors", "s4", "s8", "s16", "s32"]
DIAG = [
    "Z0",
    "eo",
    "ej",
    "p",
    "O",
    "J",
    "R",
    "X",
    "V",
    "RV",
    "W",
    "W1",
    "V8",
    "linear",
    "screenD",
]
OTHER = [a + "." + b for a, b in product(["constant", "noW", *REG], ["off", "11"])] + [
    "h1frequency",
    "h1continuous",
    "Adaptive+Global",
    "Global+Adaptive",
    "Adaptive+Original",
    "Original+Adaptive",
]
ALL = STATES + DIAG + OTHER
ORDER = ["p", "O", "J", "V"]
FIELDS = ["hC", "p", "O", "J", "V", "eo", "ej", "X", "W", "W1"]
FIT = [91220001, 91219002]


def jobs():
    return [
        dict(
            seed=k,
            name=n,
            steps=1200,
            kind="H0" if "." not in n else "H1",
            run=f"jobs/{k}/{n}",
        )
        for k in SEEDS
        for n in [*ROWS[2:], *[s for s in STATES if s != D and not s.endswith(".off")]]
    ]


def cfg():
    assert len(jobs()) == 51 and len(STATES) == 20 and len(set(ALL)) == len(ALL)
    return dict(
        base="5bf24b11a10b8f8dbf1e52e4971a3b8f3bd3bc97",
        parent="C.Z",
        candidate=T,
        default="Z0",
        development=2025,
        main=[2026, 2027],
        states=STATES,
        all_scores=ALL,
        permuted=["shuffle.off", "shuffle.11"],
        timing=["swap", "sync", "fixed_gate"],
        fit=FIT,
        order=ORDER,
        features=FIELDS,
        shrink=0.01,
        scale_order=[4, 8, 16, 32],
        slices=dict(frequency=[12, 28], continuous=[6, 9], errors=[1, 6]),
        shuffle=91220004,
        select=511,
        normal=1920,
        estimate="numpy float64 linear, population std >= 1e-6, z clipped +/-5",
        optim=["AdamW", 0.001, 0.0001, 1, "fp32", 1200],
        jobs=jobs(),
        train_steps=61200,
        public=[67, 1253722, 462, 240],
        query=[64629, 439946, 2652, 120],
        interval=[1000, 1024, 0.95],
        criteria=dict(
            M=0.020,
            keep=0.010,
            lag=0.92,
            h=0.88,
            drop=0.010,
            weak="AUC and empirical TPR above C",
            required="both main M>C, both domains>C, lower CI>0",
        ),
        weight_check="Adaptive.off-Global.off plus constant and shuffle",
    )


if __name__ == "__main__":
    write(SRC / "plan.json", cfg())
