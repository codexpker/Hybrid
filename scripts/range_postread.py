"""Pair new source-only normalization controls to the archived full read."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]/"docs/experiments/lag_masked/range_restoration"
OUT = ROOT/"normalization"
METRICS = ["AP","ROC_AUC","VUS_PR","VUS_ROC"]
LABELS = {"l2":"L2 norm", "layer_norm":"LayerNorm"}


def comparisons():
    loaded = pd.read_csv(OUT/"entity.csv",float_precision="round_trip")
    reference = pd.read_csv(ROOT/"confirmation/sealed/entity.csv",float_precision="round_trip")
    keep = reference.query("arm=='C' and mode=='Z' and axis=='original' and panel=='public'")
    keys = ["seed","task","start","stop","points","positives","axis","panel","mode"]
    assert len(keep) == 90 and len(loaded) == 180
    assert loaded.AP_ROC_check.max() < 1e-10
    assert set(loaded.seed) == {2025,2026,2027}
    assert (loaded.groupby(["arm","seed"]).task.nunique() == 30).all()
    metadata = pd.read_csv(OUT/"identity.csv")
    keys_sha = metadata.set_index(["arm","seed"],verify_integrity=True).selected_sha
    assert len(keys_sha) == 6
    assert all(keys_sha.loc[r.arm,r.seed] == r.checkpoint for r in loaded.itertuples())
    receipts = pd.read_csv(OUT/"scoring.csv")
    assert len(loaded.merge(receipts, on=["arm","seed","task","checkpoint","bank"],
                            validate="1:1")) == 180
    assert set(loaded.arm) == set(LABELS)
    parts = []
    for arm, block in loaded.groupby("arm"):
        pairs = block.merge(keep[keys+["domain"]+METRICS],on=keys,validate="1:1",suffixes=("","_ref"))
        assert len(pairs) == 90 and pairs[METRICS].notna().all().all()
        for m in METRICS:
            pairs[m+"_diff"] = pairs[m+"_ref"] - pairs[m]
        parts.append(pairs)
    raw = pd.concat(parts,ignore_index=True)
    raw["domain"] = raw.domain.replace({"SWAT":"SWaT"})
    metrics = METRICS+[m+"_diff" for m in METRICS]
    means = raw.groupby(["arm","domain","seed"])[metrics].mean().reset_index()
    assert len(means) == 18
    return raw, means


def extend(structure):
    _, per = comparisons()
    rows = []
    for (arm, domain), block in per.groupby(["arm","domain"]):
        row = structure[(structure.domain == domain)&(structure.method == "Ours")].iloc[0].to_dict()
        row.update(method=LABELS[arm],model=LABELS[arm])
        for m in METRICS:
            row[m],row[m+"_sd"] = block[m].mean(),block[m].std()
            assert abs(row[m]+block[m+"_diff"].mean()-structure[
                (structure.domain==domain)&(structure.method=="Ours")][m].item()) < 1e-10
        rows.append(row)
    return pd.concat([structure,pd.DataFrame(rows)],ignore_index=True)


def efficiency():
    parts = [pd.read_csv(OUT/f"efficiency_{x}.csv") for x in ("A","C","TimeRadar","LEFT")]
    data = pd.concat(parts,ignore_index=True)
    assert data.gpu.nunique()==1 and data.dtype.nunique()==1
    data["Method"] = data.model.replace({"A":"MMA","C":"Ours"})
    data["Length"] = data.model.map({"A":192,"C":192,"LEFT":192,"TimeRadar":100})
    data["Params"] = data.parameters.map(lambda v:f"{v:,}")
    data["MMAC"] = data.dense_products_mac_per_window.map(lambda v:f"{v/1e6:.1f}" if pd.notna(v) else "—")
    for name,f in [("Median","median_ms"),("P95","p95_ms"),("Rate","windows_per_second"),("MiB","allocated_mib")]:
        data[name] = data[f].map(lambda v:f"{v:.2f}")
    return data.rename(columns={"channels":"J","batch":"Batch"})[
        ["Method","Length","J","Batch","Params","MMAC","Median","P95","Rate","MiB"]]


if __name__ == "__main__":
    raw, means = comparisons()
    raw.to_csv(OUT/"paired_device.csv",index=False)
    means.to_csv(OUT/"paired_run.csv",index=False)
    means.groupby(["arm","domain"]).agg({m+"_diff":["mean","std","min","max"] for m in METRICS}).to_csv(OUT/"paired_summary.csv")
    eff = efficiency()
    eff.to_latex(OUT/"efficiency.tex",index=False,escape=True,column_format="lrrrrrrrrr")
