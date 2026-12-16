"""Extract original pulse scores only, no new forward pass."""

from pathlib import Path
import numpy as np
import pandas as pd
from ..time_generic_attribution.design import digest
from .freeze import OLD, ROOT


def extract():
    path = ROOT / "archive"
    path.mkdir(exist_ok=True, parents=True)
    idx = pd.read_csv(OLD / "controlled_banks.csv")
    for item in idx[idx.arm.isin(["Base", "Interaction", "Normal"])].itertuples():
        assert digest(Path(item.base)) == item.sha256
        with np.load(item.base) as b:
            values = {}
            for j in range(3):
                a = b[f"timing{j}"][:, :, 0]
                r = b[f"receiver{j}"]
                values[f"time{j}_system"] = a.mean(-1)
                values[f"time{j}_local"] = a[:, np.arange(len(r)), r]
            np.savez_compressed(
                path / f"{item.kind}{item.seed}_{item.arm}_{item.lag}_{item.noise}.npz",
                **values,
            )


if __name__ == "__main__":
    extract()
