"""Publish record-level interactions and matched mechanism summaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CELLS = ("EE", "LL", "EL", "LE")
VARIABLES = [f"s{c}" for c in range(8)]
BOOT = 2000
TOL = 1e-6
SCALE_FLOOR = 1e-8
PRIVATE = Path("results/lag_masked_propagation_timing_v1")
DOCS = Path("docs/experiments/lag_masked/range_restoration/propagation_timing")


def aucs(values):
    def auc(negative, positive):
        return roc_auc_score(np.r_[np.zeros(len(negative)), np.ones(len(positive))],
                             np.r_[negative, positive])
    ee,ll,el,le = values
    return (auc(ee,el), auc(ll,le), auc(np.r_[ee,ll], np.r_[el,le]))


def interactions(x):
    return ((x[2]+x[3])-(x[0]+x[1]))/2


def interval(x, index):
    return np.quantile(x[index].mean(-1),[.025,.975])


def reduce(group):
    split = group.set_index(["cell","record"]).sort_index()
    matrix = split.loc[list(CELLS),VARIABLES].to_numpy().reshape(4,96,8)
    system = split.loc[list(CELLS),"system"].to_numpy().reshape(4,96)
    receiver = split.loc["EE","receiver"].to_numpy()
    sender = split.loc["EE","sender"].to_numpy()
    idx = np.arange(96)
    truth = matrix[:,idx,receiver]
    d = interactions(system)
    var = interactions(matrix)/8
    np.testing.assert_allclose(d,var.sum(-1),atol=2e-6,rtol=2e-6)
    tolerance = TOL * np.maximum(1.,np.abs(system).max(0))
    signs = np.where(abs(d)<=tolerance,0,np.sign(d))
    spread = split.loc["clean_ref","system"].std(ddof=1)
    norm = d/spread if spread>=SCALE_FLOOR else np.full_like(d,np.nan)
    surplus = var.sum(1)-var[idx,sender]-var[idx,receiver]
    primary = aucs(system)
    local = aucs(truth)
    stats = dict(clean_sd=spread,system_EL_EE=primary[0],system_LE_LL=primary[1],
                 system_balanced=primary[2],local_EL_EE=local[0],
                 local_LE_LL=local[1],local_balanced=local[2])
    frame = pd.DataFrame(dict(record=idx,D_rel=d,clean_normalized=norm,sign=signs,
        sender_contribution=var[idx,sender],receiver_contribution=var[idx,receiver],other_contribution=surplus,
        **{f"D_{c}":var[:,c] for c in range(8)}))
    if "bypass_receiver" in split and split.bypass_receiver.notna().any():
        bypass = split.loc[list(CELLS),"bypass_receiver"].to_numpy().reshape(4,96)
        shift = split.loc[list(CELLS),"read_prediction_abs"].to_numpy().reshape(4,96)
        frame["read_prediction_abs"] = shift.mean(0)
        frame["receiver_D_with_read_minus_bypass"] = interactions(truth-bypass)/8
    return stats,frame


def describe(records, boot):
    conditions = [d.sort_values("record") for _,d in records.groupby(["lag","noise"])]
    def arr(col): return np.asarray([c[col].to_numpy() for c in conditions])
    d = arr("D_rel")
    norm = arr("clean_normalized")
    signs = arr("sign")
    # Each sampled base record contributes across all its lag/noise strata.
    low, high = interval(d.mean(0),boot)
    median_lo, median_hi = np.quantile(np.median(d[:,boot],axis=(0,2)),[.025,.975])
    clean_valid = np.isfinite(norm).all()
    nl,nh = interval(norm.mean(0),boot) if clean_valid else (np.nan,np.nan)
    out = dict(D_mean=d.mean(),D_median=np.median(d),D_lo=low,D_hi=high,
               D_median_lo=median_lo,D_median_hi=median_hi,
               D_norm_mean=norm.mean() if clean_valid else np.nan,D_norm_lo=nl,D_norm_hi=nh,
               positive=(signs>0).mean(), negative=(signs<0).mean(),tie=(signs==0).mean())
    for name, encoded in (("positive",1),("negative",-1),("tie",0)):
        out[f"{name}_lo"],out[f"{name}_hi"] = interval((signs==encoded).mean(0),boot)
    for field in ("sender_contribution","receiver_contribution","other_contribution",
                  "read_prediction_abs","receiver_D_with_read_minus_bypass"):
        if field in records and records[field].notna().all():
            out[field] = records[field].mean()
    return out


def analyze(data, location, manifest, output):
    output.mkdir(parents=True,exist_ok=True)
    key = ["arm","seed","bank","lag","noise"]
    assert not data.duplicated(key+["record","cell"]).any()
    assert len(data)==26*2*6*96*5 and data.groupby(key).size().eq(480).all()
    boot = dict(zip(sorted(data.bank.unique()),np.random.default_rng(2026121011).integers(96,size=(2,BOOT,96)),strict=True))
    single, records = [], []
    for identity,g in data.groupby(key):
        m,r = reduce(g)
        tags = dict(zip(key,identity,strict=True))
        r = r.assign(**tags)
        if tags["arm"] in ("A","F","amplitude"):
            assert r.sign.eq(0).all(),(identity,float(r.D_rel.abs().max()))
        records.append(r)
        single.append({**tags,**m,**describe(r,boot[tags["bank"]])})
    detail = pd.DataFrame(single)
    pairs = pd.concat(records,ignore_index=True)
    summary = []
    for ids,g in pairs.groupby(key[:3]):
        tags = dict(zip(key[:3],ids,strict=True))
        m = detail.merge(pd.DataFrame([tags]),on=key[:3],validate="many_to_one")
        assert len(m)==6
        stats = m[[c for c in m if c.startswith(("system_","local_"))]].mean().to_dict()
        summary.append({**tags,**stats,**describe(g,boot[tags["bank"]])})
    assert len(location)==3*2*6*96*5
    location["history_top1"] = location.history_rank.eq(1)
    location["attention_top1"] = location.attention_rank.eq(1)
    location["same_sender_top1"] = location.attention_same_sender_lag_rank.eq(1)
    loc_rows = []
    for ids,g in location.groupby(["seed","bank","lag","noise"]):
        h = g[g.legal & g.history_rank.notna()]
        legal = g[g.legal]
        both = g[g.legal & g.history_rank.notna()]
        loc_rows.append(dict(**dict(zip(["seed","bank","lag","noise"],ids,strict=True)),
            legal=g.legal.mean(),endpoint_visible=g.complete_lag_point.mean(),history_estimable=g.history_rank.notna().mean(),
            history_top1_given_joint=h.history_top1.mean(),joint_rows=len(both),
            attention_top1_given_joint=both.attention_top1.mean(),
            attention_top1_given_legal=legal.attention_top1.mean(),
            attention_same_sender_top1=legal.same_sender_top1.mean(),mass_given_legal=legal.attention_mass.mean(),
            shared_context_max=g.shared_context_spread.max()))
    data.to_csv(output/"scores.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pairs.to_csv(output/"record_interactions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    location.to_csv(output/"localization_records.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    for frame,name in ((detail,"conditions"),(pd.DataFrame(summary),"summary"),(pd.DataFrame(loc_rows),"localization")):
        frame.to_csv(output/f"{name}.csv",index=False)
    (output/"identity.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def collect(source, output):
    folders = [source/str(i) for i in range(4)]
    if (source/"analytic"/"receipt.json").is_file():
        folders.append(source/"analytic")
    manifest = {p.name:json.loads((p/"receipt.json").read_text(encoding="utf-8")) for p in folders}
    assert all(row["inputs"]==manifest["0"]["inputs"] for row in manifest.values())
    data = pd.concat([pd.read_csv(p/"scores.csv.gz",float_precision="round_trip") for p in folders],
                     ignore_index=True).drop_duplicates()
    location = pd.concat([pd.read_csv(p/"localization.csv.gz",float_precision="round_trip") for p in folders
                          if (p/"localization.csv.gz").is_file()],ignore_index=True)
    analyze(data,location,manifest,output)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=PRIVATE)
    cli.add_argument("--output",type=Path,default=DOCS/"sealed")
    cli.add_argument("--recompute-sealed",action="store_true")
    cfg=cli.parse_args()
    if cfg.recompute_sealed:
        if cfg.source.resolve()==cfg.output.resolve():
            cli.error("Use a separate output directory to preserve the input seal.")
        manifest=json.loads((cfg.source/"identity.json").read_text(encoding="utf-8"))
        scores=pd.read_csv(cfg.source/"scores.csv.gz",float_precision="round_trip")
        location=pd.read_csv(cfg.source/"localization_records.csv.gz",float_precision="round_trip")
        analyze(scores,location,manifest,cfg.output)
    else:
        collect(cfg.source,cfg.output)
