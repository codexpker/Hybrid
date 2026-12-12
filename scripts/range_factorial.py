"""Match devices and seeds before macro averaging. No score fusion or model selection."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs/experiments/lag_masked/range_restoration"
OUT = ROOT/"factorial"
K = ["AP","ROC_AUC","VUS_PR","VUS_ROC"]
CELLS = {"sync_time":"Time synchronous", "D":"Time delayed", "G":"Adaptive synchronous",
         "C":"Adaptive delayed"}
EFFECTS = {
    "Coordinate at zero lag": {"G":1,"sync_time":-1},
    "Coordinate with lags": {"C":1,"D":-1},
    "Lags in time": {"D":1,"sync_time":-1},
    "Lags with adaptive order": {"C":1,"G":-1},
    "Joint gain": {"C":1,"sync_time":-1},
    "Interaction": {"C":1,"D":-1,"G":-1,"sync_time":1},
}


def read(file):
    return pd.read_csv(OUT/file,float_precision="round_trip")


def matched():
    public = read("../confirmation/sealed/entity.csv").query(
        "panel=='public' and mode=='Z' and axis=='original'")
    syn = read("entity.csv")
    receipt = read("scoring.csv")
    assert len(syn)==len(receipt)==90 and syn.arm.eq("sync_time").all()
    assert len(syn.merge(receipt,on=["arm","seed","task","checkpoint","bank"],validate="1:1"))==90
    identity = read("identity.csv").set_index("seed",verify_integrity=True)
    assert set(identity.index)=={2025,2026,2027}
    assert all(r.checkpoint==identity.loc[r.seed,"selected_sha"] for r in syn.itertuples())
    keys = ["seed","task","axis","start","stop","points","positives","panel","mode"]
    ref = public.query("arm=='C'")[keys+["domain"]]
    assert len(ref)==90
    rows = []
    for a in CELLS:
        block = syn if a=="sync_time" else public[public.arm.eq(a)]
        assert len(block)==90 and block.AP_ROC_check.max()<1e-10
        j = ref.merge(block[keys+K],on=keys,validate="1:1")
        assert len(j)==90 and np.isfinite(j[K]).all().all()
        j.domain = j.domain.replace({"SWAT":"SWaT"})
        rows.append(j.set_index(["seed","domain","task"])[K].sort_index())
    cells = dict(zip(CELLS, rows))
    effects = {effect:sum(cells[a]*w for a,w in weights.items()) for effect,weights in EFFECTS.items()}
    np.testing.assert_allclose(effects["Joint gain"], effects["Lags in time"]+effects["Coordinate with lags"],
                               rtol=0,atol=1e-14)
    np.testing.assert_allclose(effects["Interaction"], effects["Coordinate with lags"]-
                               effects["Coordinate at zero lag"],rtol=0,atol=1e-14)
    raw = pd.concat({**{CELLS[a]:df for a,df in cells.items()},**effects},names=["estimate"]).reset_index()
    groups = raw.groupby(["estimate","domain","seed"])
    assert (groups.task.nunique() == groups.size()).all()
    assert groups.size().xs("SMD",level="domain").eq(28).all()
    assert len(raw)==900 and len(groups)==90
    seed = groups[K].mean().reset_index()
    return raw,seed


def stats(data, group):
    by = data.groupby(group,sort=False)[K]
    assert by.size().eq(3).all()
    return by.mean().join(by.std(ddof=1).add_suffix("_sd")).reset_index()


def extend(structure):
    _,runs = matched()
    extra = []
    for r in stats(runs,["estimate","domain"]).to_dict("records"):
        name = r.pop("estimate")
        domain = r.pop("domain")
        if name not in CELLS.values():
            continue
        label = dict(zip(CELLS.values(), ("Sync. time","Fixed time","Zero lag","Ours")))[name]
        panel = structure[structure.domain==domain].set_index("method")
        if label == "Sync. time":
            extra.append({**panel.loc["Ours"].to_dict(), "method":label, "model":label, **r})
        else:
            for k,v in r.items():
                assert abs(panel.loc[label,k]-v)<1e-10
    return pd.concat([structure,pd.DataFrame(extra)],ignore_index=True)


def skab(*, export_pairs=False):
    files = read("skab/files.csv")
    banks = read("skab/banks.csv")
    protocol = hashlib.sha256((OUT/"SKAB_PROTOCOL.md").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    assert banks.protocol.eq(protocol).all() and banks.windows.eq(files.scored.sum()).all()
    arch = read("../confirmation/sealed/entity.csv").query("panel=='public' and mode=='Z' and axis=='original'")
    weights = pd.concat([arch,read("entity.csv")])[["arm","seed","checkpoint"]].drop_duplicates()
    assert len(banks.merge(weights,on=["arm","seed","checkpoint"],validate="1:1"))==9
    eligible = set(files.loc[files.ranked>0,"file"])
    block = read("skab/file_scores.csv")
    assert block.groupby(["arm","seed"]).file.apply(lambda x:set(x)==eligible).all()
    assert len(block)==9*len(eligible)
    df = block.set_index(["arm","seed","file"],verify_integrity=True)[K]
    frames = {arm:df.loc[arm] for arm in ("A","sync_time","C")}
    frames.update({"C minus MMA":frames["C"]-frames["A"],"C minus sync":frames["C"]-frames["sync_time"]})
    new = pd.concat(frames,names=["estimate"]).reset_index()
    seed = new.groupby(["estimate","seed"])[K].mean().reset_index()
    if export_pairs:
        stats(new,["estimate","file"]).to_csv(OUT/"skab/paired_file.csv",index=False)
    return stats(seed,["estimate"])


def paper():
    _,runs = matched()
    means = stats(runs,["estimate","domain"])
    def md(rows, header):
        return "\n".join(["| "+" | ".join(row)+" |" for row in
                          [header, ["---"]+["---:"]*(len(header)-1),*rows]])
    rows = []
    for dataset in ("PSM","SWaT","SMD"):
        tab = means[means.domain==dataset].set_index("estimate")
        for label in EFFECTS:
            pixels = tab.loc[label]
            rows.append([dataset+" / "+label]+[f"{pixels[m]:+.4f} ({pixels[m+'_sd']:.4f})" for m in K])
    cols = ["AP","ROC-AUC","VUS-PR","VUS-ROC"]
    external = skab().set_index("estimate")
    transfer = []
    for key,label in zip(["A","sync_time","C","C minus MMA","C minus sync"],
                         ["MMA","Synchronous time","Full model","Full minus MMA","Full minus synchronous"]):
        g = external.loc[key]
        transfer.append([label]+[f"{g[m]:.4f} ({g[m+'_sd']:.4f})" for m in K])
    return md(rows,["Dataset / contrast"]+cols),md(transfer,["Frozen detector"]+cols)


if __name__=="__main__":
    raw,seed = matched()
    raw.to_csv(OUT/"device_run.csv",index=False)
    seed.to_csv(OUT/"run.csv",index=False)
    stats(seed,["estimate","domain"]).to_csv(OUT/"summary.csv",index=False)
    devices = stats(raw[raw.domain=="SMD"],["estimate","task"])
    devices.to_csv(OUT/"device.csv",index=False)
    records = []
    for name,b in devices.groupby("estimate"):
        if name in EFFECTS:
            for m in K:
                v = b[m]
                records.append(dict(contrast=name,metric=m,median=v.median(),device_sd=v.std(),
                                    win=(v>0).sum(),tie=(v==0).sum(),loss=(v<0).sum()))
    pd.DataFrame(records).to_csv(OUT/"distribution.csv",index=False)
    skab(export_pairs=True).to_csv(OUT/"skab/summary.csv",index=False)
    pair, external = paper()
    (OUT/"paired.md").write_text(pair+"\n\n"+external+"\n",encoding="utf8")
