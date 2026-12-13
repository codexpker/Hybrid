"""Rebuild the supplemental public-order contrasts and the fixed-event replay checks."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]/"docs/experiments/lag_masked/range_restoration"
ROOT = BASE/"global_order"
MET = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
DOM = ["PSM", "SWaT", "SMD"]
KEYS = ["task","seed"]
SEEDS = [2025,2026,2027]


def load(path):
    return pd.read_csv(path, float_precision="round_trip")


def domain(task):
    return "SMD" if task.startswith("machine-") else {"PSM":"PSM", "SWAT":"SWaT"}[task]


def save(name, frame):
    frame.to_csv(ROOT/(name+".csv"),index=False,lineterminator="\n")


def verify_export():
    for line in (ROOT/"measurements.txt").read_text().splitlines():
        sha, name = line.split()
        raw = (ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        assert hashlib.sha256(raw).hexdigest() == sha, name


def support():
    archive=pd.concat([load(BASE/path/"entity.csv") for path in
                       ["paper_completion","confirmation/sealed"]],ignore_index=True)
    archive=archive[(archive.task.str.startswith("machine-")) & archive.arm.isin(["A","C"]) &
                    (archive.axis=="original") & (archive.panel=="query") &
                    archive["mode"].isin(["F","normal_support"])]
    pairs=archive.groupby(["task","arm","seed"])
    assert len(pairs)==60 and pairs["mode"].nunique().eq(2).all() and pairs.size().eq(2).all()
    assert pairs[["start","stop","points","positives"]].nunique().eq(1).all().all()
    equal=pairs[["checkpoint"]+MET].nunique().eq(1).all(axis=1)
    assert equal.sum()==6 and set(equal[equal].index.get_level_values("task"))=={"machine-3-4"}
    scales = load(ROOT/"source_scale.csv").set_index(["seed","arm"])
    result = []
    for seed in SEEDS:
        for arm in ["A","C"]:
            file = ROOT/f"audit/{seed}_{arm}"
            receipt = json.loads(file.with_suffix(".json").read_text())
            assert receipt["score_arrays_equal"] and receipt["final_model_and_adam_exact"]
            assert pairs.get_group(("machine-3-4",arm,seed)).checkpoint.eq(receipt["checkpoint"]).all()
            rows = load(file.with_suffix(".csv"))
            assert (rows.arm==arm).all() and (rows.seed==seed).all()
            assert rows.step.tolist()==list(range(1,241))
            assert rows.scale.iloc[0] == scales.loc[(seed,arm),"scale"]
            assert rows.scale.nunique()==1 and np.isfinite(rows.select_dtypes("number")).all().all()
            np.testing.assert_allclose(rows.arg_max,1-rows.gap_min/rows.scale,rtol=2e-6)
            np.testing.assert_allclose(rows.arg_min,1-rows.gap_max/rows.scale,rtol=2e-6)
            r = dict(seed=seed,arm=arm,scale=rows.scale.iloc[0],
                     min_gap=rows.gap_min.min(),max_gap=rows.gap_max.max(),
                     min_arg=rows.arg_min.min(),max_arg=rows.arg_max.max(),
                     softplus_min=rows.q_min.min(),softplus_max=rows.q_max.max(),
                     zero_terms=rows.q_zero.sum(),clipped_steps=(rows.grad>1).sum())
            for metric in ["pair","rank_grad","grad","pre_clip_delta","post_clip_delta",
                           "step_norm","adam_delta"]:
                v=rows[metric]
                r[metric+"_nonzero"]=(v>0).sum()
                r[metric+"_min"]=v.min()
                r[metric+"_max"]=v.max()
            result.append(r)
    save("support",pd.DataFrame(result))


def public():
    x=load(ROOT/"entity.csv")
    old=load(BASE/"confirmation/sealed/entity.csv")
    old=old[(old.panel=="public")&(old.axis=="original")&(old["mode"]=="Z")]
    assert x.arm.eq("global_order").all() and x["mode"].eq("Z").all()
    assert x.panel.eq("public").all() and x.axis.eq("original").all()
    check=load(ROOT/"banks.csv")
    chk=load(ROOT/"orders.csv")
    curves=load(ROOT/"curves.csv")
    matched=load(ROOT/"paired_source.csv").set_index("seed")
    identity=load(ROOT/"identity.csv").set_index("seed")
    for seed in SEEDS:
        assert matched.loc[seed,"warm"]==identity.loc[seed,"warm"]
        assert matched.loc[seed,"source_plan"]==identity.loc[seed,"plan"]
        assert old[(old.arm=="C")&(old.seed==seed)].checkpoint.eq(matched.loc[seed,"parent"]).all()
        c=curves[curves.seed==seed]
        z=chk[chk.seed==seed].set_index("which")
        assert c.step.tolist()==list(range(0,4001,200))
        assert c.loc[c["select"].idxmin(),"step"]==z.loc["selected","step"]
        assert identity.loc[seed,"selected_sha"]==z.loc["selected","checkpoint"]
        assert z.loc["initial","alpha"]==.5 and z.loc["final","step"]==4000
        assert z.loc["final","adam_second_moment"]>0
        assert x[x.seed==seed].checkpoint.eq(z.loc["selected","checkpoint"]).all()
    assert len(x)==len(check)==90 and x.AP_ROC_check.max()<1e-10
    assert len(x.merge(check,on=KEYS+["bank"],validate="1:1").query("parent==checkpoint"))==90
    def index(a):
        assert len(a)==90 and not a.duplicated(KEYS).any()
        return a.set_index(KEYS).sort_index()
    inputs={"Global":index(x)}
    for name,arm in [("Contextual","C"),("Time","D"),("Fourier","E")]:
        ref=index(old[old.arm==arm])
        keys=["start","stop","points","positives"]
        pd.testing.assert_frame_equal(ref[keys],inputs["Global"][keys],check_dtype=False)
        inputs[name]=ref
    blocks={name:a[MET] for name,a in inputs.items()}
    for name in ("Global","Time","Fourier"):
        blocks["Contextual - "+name]=blocks["Contextual"]-blocks[name]
    # Descriptive comparison requested during review. No extra model selection.
    sync=index(load(BASE/"factorial/entity.csv"))
    assert sync.arm.eq("sync_time").all() and sync["mode"].eq("Z").all()
    assert sync.panel.eq("public").all() and sync.axis.eq("original").all()
    pd.testing.assert_frame_equal(sync[keys],inputs["Global"][keys],check_dtype=False)
    blocks["Global - synchronous (post hoc)"]=blocks["Global"]-sync[MET]
    data=pd.concat(blocks,names=["comparison"]).reset_index()
    data["domain"]=data.task.map(domain)
    assert data[MET].notna().all().all()
    save("device_run",data)
    device=data.groupby(["domain","task","comparison"])[MET].mean().reset_index()
    save("device",device)
    runs=data.groupby(["domain","seed","comparison"])[MET].mean().reset_index()
    save("run",runs)
    summary=runs.groupby(["domain","comparison"])[MET].agg(["mean","std"])
    summary.columns=["_".join(z) for z in summary.columns]
    save("summary",summary.reset_index())
    out=[]
    for name,g in device[device.domain=="SMD"].groupby("comparison"):
        if " - " not in name:
            continue
        assert len(g)==28
        for metric in MET:
            v=g.set_index("task")[metric]
            positive=v[v>0].sort_values(ascending=False)
            out.append(dict(comparison=name,metric=metric,median=v.median(),
                            mean=v.mean(),sd_devices=v.std(),wins=(v>0).sum(),ties=(v==0).sum(),
                            losses=(v<0).sum(),min=v.min(),max=v.max(),
                            top3=" ".join(positive.index[:3]),
                            top3_share=positive.head(3).sum()/positive.sum() if len(positive) else np.nan,
                            remaining_mean=v.drop(positive.index[:3]).mean()))
    save("concentration",pd.DataFrame(out))
    ctx=load(ROOT/"contextual.csv")
    assert len(ctx)==90 and not ctx.duplicated(KEYS).any()
    assert len(ctx.merge(inputs["Contextual"].reset_index(),on=KEYS+["checkpoint"],validate="1:1"))==90
    for file,col,n in [("positions","position",12),("windows","index",256)]:
        frame=load(ROOT/(file+".csv"))
        assert len(frame)==n*90 and not frame.duplicated(KEYS+[col]).any()
        a=frame.groupby(KEYS)["mean"].mean()
        np.testing.assert_allclose(a,ctx.groupby(KEYS)["mean"].mean(),rtol=1e-10)
    save("distribution",ctx.groupby(ctx.task.map(domain).rename("domain")).mean(numeric_only=True)
         .drop(columns=["seed"]).reset_index())


def publication():
    rows=load(ROOT/"summary.csv").set_index(["domain","comparison"])
    order=["Global","Contextual","Contextual - Global"]
    txt=["| Dataset | Order | AP | ROC-AUC | VUS-PR | VUS-ROC |","|---|---|---|---|---|---|"]
    for d in DOM:
        for label in order:
            s=rows.loc[(d,label)]
            cols=[f"{s[k+'_mean']:.5f} ± {s[k+'_std']:.5f}" for k in MET]
            txt.append("| "+" | ".join([d,label]+cols)+" |")
    tab1="\n".join(txt)
    context=load(ROOT/"distribution.csv").set_index("domain")
    txt=["| Dataset | Mean | SD | Q05 | Median | Q95 | Window SD | Patch SD | Prediction | Score |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for d in DOM:
        values=[f"{v:.5f}" for v in context.loc[d,["mean","sd","q05","median","q95",
                        "window_sd","patch_sd","prediction_mae","score_mae"]]]
        txt.append("| "+" | ".join([d]+values)+" |")
    machines=load(ROOT/"concentration.csv")
    by_metric=machines[machines.comparison=="Contextual - Global"].set_index("metric")
    tab3=["| Metric | Median | Minimum | Maximum | Positive | Tied | Negative | Top three share |",
          "|---|---|---|---|---|---|---|---|"]
    for k in MET:
        r=by_metric.loc[k]
        cols=[f"{r[v]:.5f}" for v in ("median","min","max")]
        counts=[str(int(r[v])) for v in ("wins","ties","losses")]
        tab3.append("| "+" | ".join([k.replace("_","-")]+cols+counts+[f"{r.top3_share:.3f}"])+" |")
    return tab1,"\n".join(txt),"\n".join(tab3)


if __name__=="__main__":
    verify_export()
    support()
    public()
    print(*publication(),sep="\n\n")
