"""Summarize the signed terms and calibration effect, from the released tables only."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


def ledger(root):
    """Exact symmetric change of c*u. Never generate a score with crossed calibrations."""
    p = Path(root) / "tables"
    src = pd.read_csv(p / "real_values.csv", float_precision="round_trip")
    keys = ["domain", "panel", "group"]
    raw = src[(src.stage == "system") & src.panel.isin(["query", "public"])]
    raw = raw.pivot(
        index=keys + ["file", "task", "component"], columns="field", values="mean"
    ).reset_index()
    sc = pd.read_csv(p / "scales.csv", float_precision="round_trip")
    co = sc.pivot(
        index=["seed", "component"], columns="method", values="coefficient"
    ).reset_index()
    a = raw.merge(co, on="component")
    assert len(a) == len(raw) * 3 and (a.new <= a.old + 1e-6).all()
    a["feature_part"] = (a.new - a.old) * (a.Uniform + a.Excess) / 2
    a["scale_part"] = (a.Excess - a.Uniform) * (a.new + a.old) / 2
    a["old_add"] = a.old * a.Uniform
    a["new_add"] = a.new * a.Excess
    a["net_change"] = a.new_add - a.old_add
    np.testing.assert_allclose(a.feature_part + a.scale_part, a.net_change, atol=1e-10)
    cols = ["old_add", "new_add", "feature_part", "scale_part", "net_change"]
    each = a.groupby(keys + ["file", "component", "seed"], as_index=False)[cols].mean()
    macro = each.groupby(keys + ["component"], as_index=False)[cols].mean()
    total = macro.groupby(keys, as_index=False)[cols].sum()
    total["component"] = "total"
    cmp = pd.read_csv(p / "scale_summary.csv")
    cmp = cmp[cmp.group != "negative"].merge(total, on=keys, validate="one_to_one")
    assert len(cmp) == 18
    for left, right in [
        ("add_old", "old_add"),
        ("add_new", "new_add"),
        ("add_delta", "net_change"),
    ]:
        np.testing.assert_allclose(cmp[left], cmp[right], atol=2e-5, rtol=0)
    return pd.concat([macro, total], ignore_index=True).sort_values(
        keys + ["component"]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="folder with the tables/ subdirectory")
    p = ap.parse_args().root
    df = ledger(p)
    path = p / "tables/scale_ledger.csv"
    if path.exists():
        pd.testing.assert_frame_equal(df.reset_index(drop=True), pd.read_csv(path))
    else:
        df.to_csv(path, index=False, lineterminator="\n")
    print(len(df), "symmetric feature/scale decompositions")


if __name__ == "__main__":
    main()
