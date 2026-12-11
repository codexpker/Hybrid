"""Publish audited retrospective LEFT references from sealed common-index scores."""
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/"docs/experiments/lag_masked/range_restoration/paper_completion/left"
METRICS=["AP","ROC_AUC","VUS_PR","VUS_ROC"]
NAMES={"A Z":"MMA Z","A U":"MMA U","A S":"MMA S",
       "C Z":"Ours Z","C U":"Ours U","C S":"Ours S",
       "LEFT source":"LEFT multi-source Z","LEFT ordinary":"LEFT target U",
       "LEFT replay":"LEFT source-replay U"}


def panels():
    if not (WORK/"entity.csv").exists():
        return pd.DataFrame()
    raw=pd.read_csv(WORK/"entity.csv",float_precision="round_trip")
    identity=pd.read_csv(WORK/"identity.csv")
    assert len(raw)==270 and raw.groupby("task").method.nunique().eq(9).all()
    assert set(identity.task)==set(raw.task)
    expected={"PSM":1,"SWAT":1,"SMD":28}
    rows=[]
    for (d,method),g in raw.groupby(["domain","method"],sort=False):
        assert len(g)==g.task.nunique()==expected[d]
        for t,at in raw[raw.domain==d].groupby("task"):
            assert at.start.nunique()==at.stop.nunique()==1,t
        peer=method.startswith("LEFT")
        rows.append(dict(domain="SWaT" if d=="SWAT" else d,method=NAMES[method],
                         panel="Archived LEFT common QUERY indices, seed 2025",
                         training_seeds=1,entities=expected[d],
                         training=("Source TEP+SMD, width-specific network" if d in ("PSM","SWAT")
                                   else "Source TEP+HAI, width38 network") if peer else "Source TEP+HAI, shared variable-count model",
                         target_data=("Mixed U-FIT, no source replay" if method=="LEFT ordinary" else
                                      "Mixed U-FIT and source replay" if method.endswith(" U") or method=="LEFT replay" else
                                      "Normal source continuation" if method.endswith(" S") else "No target weight updates"),
                         context="W192; native nonoverlapping tiles" if peer else "W192/P16; five masks",
                         availability="End of tile; up to 191 samples retrospective" if peer else "Window endpoint",
                         scaling="Target normal prefix" if d in ("PSM","SWAT") else "Target normal FIT",
                         **g[METRICS].mean().to_dict()))
    return pd.DataFrame(rows)


def build():
    out=panels()
    out.to_csv(WORK/"summary.csv",index=False)
    raw=pd.read_csv(WORK/"entity.csv")
    pivot=raw.pivot(index=["domain","task","start","stop"],columns="method",values=METRICS)
    contrasts=[]
    for a,b in [("LEFT ordinary","LEFT source"),("LEFT replay","LEFT source"),
                ("LEFT replay","LEFT ordinary"),("C U","LEFT replay"),("C U","A U"),
                ("C U","C Z"),("C U","C S")]:
        z=(pivot.xs(a,axis=1,level=1)-pivot.xs(b,axis=1,level=1)).reset_index()
        z["contrast"]=a+" minus "+b
        contrasts.append(z)
    paired=pd.concat(contrasts,ignore_index=True)
    paired.to_csv(WORK/"entity_pairs.csv",index=False)
    paired.groupby(["domain","contrast"])[METRICS].mean().to_csv(WORK/"contrasts.csv")
    text=["# Audited LEFT adaptation reference","The complete pre-existing SMD28 multi-source LEFT banks were located and re-evaluated. Three archived LEFT endpoints and six MMA/C endpoints are evaluated on the same time indices within each task. This is a single training seed. LEFT uses native retrospective scores available at the end of its nonoverlapping 192-point tile. The MMA/C scores are endpoint scores. Training pools, widths and target exposure remain method-specific.",
          out[["domain","method",*METRICS]].to_markdown(index=False,floatfmt=".6f"),
          "PSM and SWaT retain the full registered C QUERY. SMD uses the per-device coverage intersection because the LEFT banks omit their incomplete final tile. The original C full-QUERY results are preserved in the main three-seed panel. Relative changes below describe these archived training programs. LEFT U and C U have different exposure/regularization schedules, and their comparison does not isolate a single architecture operation.",
          paired.groupby(["domain","contrast"])[METRICS].mean().to_markdown(floatfmt=".6f"),
          "[Exact per-task rows](entity.csv) · [Checkpoints, source pools, scaling and score availability](identity.csv) · [Per-device paired differences](entity_pairs.csv)"]
    (WORK/"RESULTS.md").write_text("\n\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    build()
