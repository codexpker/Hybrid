from pathlib import Path
from ..preserved_own_read.design import SEEDS, PARENTS, ARMS as ORIGINAL

__all__ = [
    "SEEDS",
    "PARENTS",
    "ROOT",
    "ARM",
    "ARMS",
    "PAIRS",
    "POLICY",
    "CAL",
    "CODE",
    "FLOW",
]
ROOT = Path("results/lag_masked_clean_read_ablation_v1")
ARM = "Clean-Read"
POLICY = "DN-Read"
ARMS = ORIGINAL + (ARM,)
PAIRS = ((POLICY, ARM), (ARM, "G-O0"), (ARM, "G-M0"))
CODE = "57f5e04d3dff02ec8cefa662ffbe6247fcaec6f1de394b579ab78fc32b600259"
FLOW = "f86e9877167e20538385dd21ed68164300d3df081ae8a0dde4ace13435a6e117"
CAL = {
    2025: (
        "9a84223b1391d45b86b4f2f32cd0a094b13b2aa7f5b23024017c3e3747f4a9c6",
        0.20222342014312744,
    ),
    2026: (
        "e3964bf3ff54cd2f7bf6fc8b282783ad4dd6a11490d29e76932fbd533b3043df",
        0.18611225485801697,
    ),
    2027: (
        "3ca176cd9d07765a4ba32903e03bfe6111fa993f4befa43be962a2204939e3d8",
        0.274960532784462,
    ),
}
