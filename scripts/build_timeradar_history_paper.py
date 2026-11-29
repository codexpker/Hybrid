"""Render the TimeRadar study tables and SMD device distributions from sealed CSVs."""
from argparse import ArgumentParser
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"]="timeradar-history-context"
import matplotlib.pyplot as plt


METRICS=("AP","ROC_AUC","VUS_PR","VUS_ROC")
LABELS=("AP","ROC-AUC","VUS-PR","VUS-ROC")
DOMAINS={"PSM":"PSM","SWAT":"SWaT","SMD":"SMD"}
NAMES={
    "history":"History-conditioned TimeRadar",
    "native":"Matched native TimeRadar continuation",
    "official":"Official TimeRadar",
    "DADA":"DADA",
    "TimeRCD":"TimeRCD (FIT-only statistics)",
    "LEFT":"LEFT (target-normal training)",
    "CATCH":"CATCH",
    "PCA":"PCA residual",
    "Level deviation":"Level deviation",
    "native_Z":"Native Z",
    "history_Z":"History Z",
    "native_U":"Native U",
    "joint_U":"History joint U",
    "frozen_U":"History frozen U",
    "native_F":"Native F",
    "history_F":"History F",
    "no_project_source_F":"History F without project source training",
    "normal_only_F":"History normal support only",
    "self_history":"Own-variable historical context",
    "fine_history":"Fine-scale historical context",
}
PUBLIC=tuple(NAMES)[:9]
ZU=("native_Z","history_Z","native_U","joint_U","frozen_U")
F=("native_F","history_F","no_project_source_F","normal_only_F")


def load(path):
    with path.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def num(value, signed=False):
    return format(float(value),"+.6f" if signed else ".6f") if value not in (None,"") else "NA"


def table(header, body):
    return "\n".join("| "+" | ".join(row)+" |" for row in [header,["---"]*len(header),*body])


def public(rows):
    tabs=[]
    for start in (0,2):
        header=["Method"]+[f"{d} {m}" for d in DOMAINS.values() for m in LABELS[start:start+2]]
        body=[]
        for name in PUBLIC:
            values=[NAMES[name]]
            for d in DOMAINS:
                for k in METRICS[start:start+2]:
                    xs=[float(r[k]) for r in rows if r["dataset"]==d and r["method"]==name and r[k]]
                    values.append(num(mean(xs)) + (" ± "+num(stdev(xs)) if len(xs)>1 else "") if xs else "NA")
            body.append(values)
        tabs.append(table(header,body))
    return "\n\n".join(tabs)


def methods(rows, order, domains=DOMAINS):
    tabs=[]
    for domain in domains:
        cases={r["method"]:r for r in rows if r["dataset"]==domain}
        tabs.append(f"**{DOMAINS[domain]}**\n\n"+table(["Method",*LABELS],[
            [NAMES[m],*(num(cases[m][k]) for k in METRICS)] for m in order if m in cases]))
    return "\n\n".join(tabs)


def contrasts(rows):
    groups={}
    for r in rows:
        groups.setdefault((r["dataset"],r["method"],r["reference"]),{})[r["metric"]]=r
    return table(["Dataset","Comparison",*LABELS,"AP W/T/L"],[
        [DOMAINS[d],f"{NAMES[m]} − {NAMES[ref]}",
         *(num(values.get(k,{}).get("mean"),True) for k in METRICS),
         "/".join(values["AP"][k] for k in ("wins","ties","losses")) if "AP" in values else "NA"]
        for (d,m,ref),values in groups.items()])


def smd_zu(rows):
    spec=[("Z","native"),("Z","history"),("U","native"),("U","history"),("U","frozen_history")]
    body=[]
    for (stage,arm),method in zip(spec,ZU):
        group=[r for r in rows if r["stage"]==stage and r["arm"]==arm]
        assert len({r["entity"] for r in group})==28
        body.append([NAMES[method],*(num(mean(float(r[k]) for r in group if r[k])) for k in METRICS)])
    return table(["Method",*LABELS],body)


def controlled(rows):
    return table(["Dataset","Method","Paired ticks","Shift vs clean AUC","Amplitude vs clean AUC",
                  "Shift vs amplitude AUC"],[
        [DOMAINS[r["dataset"]],NAMES[r["arm"]],r["points"],
         *(num(r[k]) for k in ("lag_vs_clean_AUC","amplitude_vs_clean_AUC","lag_vs_amplitude_AUC"))]
        for r in rows])


def panels(evidence,smd):
    z=load(evidence/"public_summary.csv")
    f=load(evidence/"F_summary.csv")
    structure=load(evidence/"structure_summary.csv")
    return {
        "Public comparison on shared score ticks":public([r for r in z if r["panel"]=="public_common"]),
        "Full legal causal endpoint panel":methods([r for r in z if r["panel"]=="public_endpoint"],PUBLIC[:3]),
        "SMD full QUERY Z/U (28 machines)":smd_zu(load(smd/"metrics.csv")),
        "Few-shot results and exact-axis Z/U references":methods(f,ZU+F),
        "Few-shot paired changes":contrasts(load(evidence/"F_difference_summary.csv")),
        "Structural Z controls":methods(structure,("history","native","self_history","fine_history"),("PSM","SWAT")),
        "Structural paired changes":contrasts(load(evidence/"structure_difference_summary.csv")),
        "Fixed relative-shift sensitivity":controlled(load(evidence/"controlled_summary.csv")),
    }


def figure(evidence,output):
    spec=[
        ("Public Z: history minus matched native","public","public_common","history","native",28),
        ("F: history minus native","F","F","history_F","native_F",10),
        ("F: history minus history without project source training","F","F","history_F","no_project_source_F",10),
    ]
    fig,axes=plt.subplots(3,1,figsize=(9.3,6.2),constrained_layout=True)
    for ax,(title,file,panel,method,ref,n) in zip(axes,spec):
        rows=[r for r in load(evidence/f"{file}_entity_pairs.csv") if r["dataset"]=="SMD"
              and r["panel"]==panel and r["method"]==method and r["reference"]==ref]
        assert len(rows)==n
        ys=[100*float(r["AP"]) for r in rows]
        ax.bar(range(n),ys,width=.75,color=["#076b61" if y>=0 else "#ad4837" for y in ys])
        ax.axhline(0,lw=.7,color="#576672")
        ax.set_xticks(range(n),[r["task"].removeprefix("machine-") for r in rows],fontsize=8)
        ax.set_title(f"{title} (n={n})",loc="left",fontsize=10)
        ax.set_ylabel("AP change (pp)",fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
    axes[-1].set_xlabel("SMD device")
    fig.savefig(output,metadata={"Date":None})
    plt.close(fig)
    svg=output.read_text(encoding="utf-8")
    output.write_text("\n".join(line.rstrip() for line in svg.splitlines())+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("smd_archive",type=Path)
    parser.add_argument("output_figure",type=Path)
    args=parser.parse_args()
    parts=panels(args.evidence,args.smd_archive)
    content="\n\n".join(f"## {key}\n\n{tab}" for key,tab in parts.items())
    (args.evidence/"TABLES.md").write_text(f"# TimeRadar history-context results\n\n{content}\n",encoding="utf-8")
    figure(args.evidence,args.output_figure)
