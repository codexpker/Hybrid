"""Rebuild three formal method panels from per-device metrics and frozen eligibility."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METRICS=["AP","ROC_AUC","VUS_PR","VUS_ROC"]
DOMAINS=["PSM","SWaT","SMD"]
PUBLIC=["full","null","copy","official","native_240","history_240","LEFT","CATCH","PCA","DADA","TimeRCD","Level deviation"]
NAMES={"full":"Complete history model","null":"Constant history, capacity matched",
       "copy":"Copy-only source, same score","initial":"Official-start history, no project source fit",
       "self_history":"Own-variable historical encoding and read","fine_history":"Fine scale history",
       "official":"Official TimeRadar V","native_240":"Archived native continuation V",
       "history_240":"Archived history V","normal":"Normal support only"}
def label(arm,stage):
    name=NAMES.get(arm,arm)
    return name if stage=="archive" else f"{name} · {NAMES.get(stage,stage)}"


def build(root, output=None):
    output = root if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    rows=pd.read_csv(root/"entity.csv",keep_default_na=False)
    rows[METRICS]=rows[METRICS].apply(pd.to_numeric,errors="raise")
    rows["domain"]=rows.entity.map(lambda n: n if n=="PSM" else "SWaT" if n=="SWAT" else "SMD")
    eligible=set(pd.read_csv(root/"eligibility.csv").query("eligible").entity)
    assert len(eligible)==10
    keys=["domain","entity","arm","stage","panel"]
    # Reduce any repeated external training seeds inside entity before pooling devices.
    data=rows.groupby(keys,as_index=False)[METRICS].mean()
    assert len(data.query("domain=='SMD' and arm=='null' and stage=='Z' and panel=='public'"))==28
    populations={"all":data, "qualified":data[(data.domain!="SMD")|data.entity.isin(eligible)]}
    tables=[]
    summaries=[]
    def render(heading,panel,pop,methods):
        selected=populations[pop].query("panel==@panel")
        tables.extend(["## "+heading,""])
        for i in (0,2):
            header=["Method"]+[f"{d} {m.replace('_','-')}" for d in DOMAINS for m in METRICS[i:i+2]]
            body=[]
            for arm,stage in methods:
                line=[label(arm,stage)]
                for d in DOMAINS:
                    subset=selected[(selected.arm==arm)&(selected.stage==stage)&(selected.domain==d)]
                    for m in METRICS[i:i+2]:
                        values=subset[m].dropna()
                        n=len(values)
                        summaries.append(dict(group=heading,population=pop,domain=d,arm=arm,stage=stage,
                            panel=panel,metric=m,mean=values.mean(),valid=n,entities=len(subset)))
                        line.append(f"{values.mean():.6f}" if n else "NA")
                body.append(line)
            tables.extend(["| "+" | ".join(row)+" |" for row in [header,["---"]*len(header),*body]])
            tables.append("")
    tables.extend(["# Frozen three-group evaluation","",
        "Public comparisons share the historical external grid per entity; QUERY is isolated within each role. "
        "One development seed. SMD uses equal per-machine weights, and F is restricted to 10 eligible machines. "
        "Metric-specific denominators and missing cells are in macro.csv. Public external rows retain the training, "
        "scaling and timing permissions in entity.csv. CATCH on PSM averages its archived seeds.",""])
    render("1. Public detection","public","all",[(a,"Z" if a in ("full","null","copy") else "archive") for a in PUBLIC])
    render("2a. Frozen and mixed target use","query","all",[(a,s) for a in ("full","null") for s in ("Z","U")])
    render("2b. Qualified few-shot comparison","query","qualified",
        [(a,s) for a in ("full","null") for s in ("Z","U","F")]+[("full","normal"),("initial","F")])
    render("3a. Structure and source objective","public","all",[(a,"Z") for a in ("full","null","copy","self_history","fine_history")])
    for panel in ("public","query"):
        render("3b. Same-weight score components, "+panel,panel,"all",[("full",s) for s in ("Z","V_only","relation_only")])
    pd.DataFrame(summaries).to_csv(output/"macro.csv",index=False)
    (output/"TABLES.md").write_bytes(("\n".join(tables).rstrip()+"\n").encode())
    pairs=[]
    def compare(panel,pop,a,b):
        subset=populations[pop].query("panel==@panel")
        def get(method):
            return subset[(subset.arm==method[0])&(subset.stage==method[1])].set_index(["domain","entity"])[METRICS]
        left,right=get(a),get(b)
        common=left.index.intersection(right.index)
        for (domain,entity),r in (left.loc[common]-right.loc[common]).iterrows():
            pairs.append(dict(domain=domain,entity=entity,panel=panel,population=pop,
                              comparison=label(*a)+" minus "+label(*b),**r.to_dict()))
    for b in ("null","copy","fine_history","self_history"):
        compare("public","all",("full","Z"),(b,"Z"))
    for b in ("official","LEFT","native_240","history_240","Level deviation"):
        compare("public","all",("full","Z"),(b,"archive"))
    for pop in ("all","qualified"):
        for stage in ("Z","U"):
            compare("query",pop,("full",stage),("null",stage))
        for arm in ("full","null"):
            compare("query",pop,(arm,"U"),(arm,"Z"))
    for arm,stage in (("full","Z"),("full","U"),("full","normal"),("null","F"),("initial","F")):
        compare("query","qualified",("full","F"),(arm,stage))
    for panel in ("public","query"):
        for stage in ("V_only","relation_only"):
            compare(panel,"all",("full","Z"),("full",stage))
    diff=pd.DataFrame(pairs)
    diff.to_csv(output/"paired_entity.csv",index=False)
    records=[]
    group=["domain","panel","population","comparison"]
    for k,v in diff.groupby(group):
        for m in METRICS:
            x=v[m].dropna()
            records.append({**dict(zip(group,k)),"metric":m,"mean":x.mean(),"median":x.median(),"sample_sd":x.std(),
                            "wins":int((x>0).sum()),"ties":int((x==0).sum()),"losses":int((x<0).sum()),
                            "valid":len(x),"entities":len(v)})
    pd.DataFrame(records).to_csv(output/"paired_summary.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    build(p.parse_args().root)
