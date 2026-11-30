"""Render shared-axis comparisons from the frozen development package."""
import argparse
from pathlib import Path
from statistics import mean
from build_timeradar_history_paper import table, num, DOMAINS, METRICS, LABELS, load

NAMES={"full":"Full model","null":"Matched TimeRadar, constant history",
       "copy":"Full structure, copy-only training","initial":"Official start, initial history",
       "normal":"Normal support continuation","history_240":"Archived history, native V",
       "native_240":"Archived native continuation, native V","official":"Official TimeRadar V"}


def build(root):
    rows=load(root/"metrics.csv")
    output=["# Public detection, target use and mechanism", ""]
    def render(subset):
        groups={}
        for r in subset:
            groups.setdefault((r["arm"],r["stage"],r["domain"]),[]).append(r)
        for start in (0,2):
            h=["Detector","Use"]+[f"{DOMAINS[d]} {k}" for d in ("PSM","SWAT") for k in LABELS[start:start+2]]
            body=[]
            for arm,stage in dict.fromkeys(k[:2] for k in groups):
                cells=[NAMES.get(arm,arm),NAMES.get(stage,stage)]
                for d in ("PSM","SWAT"):
                    for k in METRICS[start:start+2]:
                        vals=[float(r[k]) for r in groups.get((arm,stage,d),[]) if r.get(k)]
                        cells.append(num(mean(vals)) if vals else "NA")
                body.append(cells)
            output.extend([table(h,body),""])
    output.extend(["## Public common grid","",
        "Project and official TimeRadar scores are causal at the W100 endpoint. "
        "LEFT and CATCH use target-normal training and offline window context. "
        "DADA uses offline W100 and a full normal-training scaler; TimeRCD uses offline W5000 and "
        "FIT-only scaling. PCA and level deviation use target normal statistics. All development "
        "rows use seed 2025. CATCH is the mean of three archived seeds on PSM. Missing compatible "
        "baselines are NA. The metric CSV lists each external row with its actual permissions.",""])
    render([r for r in rows if r["panel"]=="public"])
    output.extend(["## Isolated QUERY","","All comparisons below use frozen source calibration.",""])
    render([r for r in rows if r["panel"]=="query"])
    output.extend(["## Matched differences",""])
    q={(r["domain"],r["stage"],r["arm"]):r for r in rows if r["panel"]=="query"}
    pairs=[("Z","full","Z","null"),("Z","full","Z","copy"),("U","full","Z","full"),
           ("U","full","U","null"),("F","full","Z","full"),("F","full","F","null"),
           ("F","full","normal","full"),("F","full","F","initial")]
    body=[]
    for d in ("PSM","SWAT"):
        for s,a,t,b in pairs:
            left,right=q[d,s,a],q[d,t,b]
            body.append([DOMAINS[d],f"{NAMES[a]} {s} − {NAMES[b]} {t}"]+
                        [num(float(left[k])-float(right[k]),True) for k in METRICS])
    output.extend([table(["Domain","Comparison",*LABELS],body),""])
    p=load(root/"probe_metrics.csv")
    output.extend(["## Fixed source SELECT edits","",
        table(["Model","Split vs clean AUC","Common vs clean AUC","Split vs common AUC",
               "Paired score difference","Split wins / windows"],
              [[NAMES[r["arm"]],num(r["clean_vs_split"]),num(r["clean_vs_common"]),
                num(r["common_vs_split"]),num(r["paired_mean"],True),r["wins"]+"/"+r["n"]] for r in p]),""])
    (root/"TABLES.md").write_bytes("\n".join(output).encode("utf-8"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    build(p.parse_args().root)
