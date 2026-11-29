"""Build budget comparison tables and source SELECT curves from sealed metrics."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"]="timeradar-source-budget"
import matplotlib.pyplot as plt

from build_timeradar_history_paper import DOMAINS, LABELS, METRICS, NAMES, load, num, table


SHORT={"native":"Native", "history":"Full history", "self_history":"Own-variable history",
       "fine_history":"Fine-scale history"}
NAMES_BUDGET=NAMES | {f"{arm}_{budget}":f"{name}, {budget:,} budget"
    for arm,name in SHORT.items() for budget in (240,1920)}
PUBLIC=("history_240","native_240","history_1920","native_1920","self_history_240","fine_history_240",
        "self_history_1920","fine_history_1920","official","LEFT","DADA","TimeRCD","CATCH","PCA","Level deviation")
COLORS={"native":"#415469","history":"#057568","self_history":"#aa543d","fine_history":"#7256a6"}


def public_table(rows):
    parts=[]
    for start in (0,2):
        head=["Method"]+[f"{d} {m}" for d in DOMAINS.values() for m in LABELS[start:start+2]]
        body=[]
        for arm in PUBLIC:
            group=[r for r in rows if r["method"]==arm]
            cells=[NAMES_BUDGET[arm]]
            for d in DOMAINS:
                for metric in METRICS[start:start+2]:
                    x=[float(r[metric]) for r in group if r["dataset"]==d and r[metric]]
                    cells.append(num(mean(x))+(" ± "+num(stdev(x)) if len(x)>1 else "") if x else "NA")
            body.append(cells)
        parts.append(table(head,body))
    return "\n\n".join(parts)


def contrasts(rows):
    groups={}
    for r in rows:
        groups.setdefault((r["dataset"],r["method"],r["reference"]),{})[r["metric"]]=r
    methods=NAMES_BUDGET | {f"history_minus_{arm}_{budget}":f"History advantage over {SHORT[arm]}, {budget:,}"
        for arm in ("native","self_history","fine_history") for budget in (240,1920)}
    return table(["Domain","Contrast",*LABELS,"AP W/T/L"],[
        [DOMAINS[d],f"{methods[m]} − {methods[r]}",*(num(v[k]["mean"],True) for k in METRICS),
         "/".join(v["AP"][k] for k in ("wins","ties","losses"))] for (d,m,r),v in groups.items()])


def curve_figure(rows,output):
    fig,axes=plt.subplots(2,3,figsize=(11,5.1),constrained_layout=True)
    for row,fold in enumerate(("tep_smd","tep_hai")):
        data=[r for r in rows if r["fold"]==fold]
        for col,(metric,label) in enumerate((("copy","Copy MSE"),("E_full","Mean reconstruction error"),
                                            ("V_full","Sample variance"))):
            ax=axes[row,col]
            for arm in SHORT:
                group=[r for r in data if r["arm"]==arm]
                if group:
                    ax.plot([int(r["step"]) for r in group],[float(r[metric]) for r in group],
                            label=SHORT[arm],color=COLORS[arm],linewidth=1.4)
                    selected,=[r for r in group if r["selected"]=="True"]
                    ax.scatter(int(selected["step"]),float(selected[metric]),color=COLORS[arm],s=16)
            ax.axvline(240,color="#8b939a",linewidth=.8,linestyle="--")
            ax.set_title(("TEP + SMD" if row==0 else "TEP + HAI")+" | "+label,fontsize=10)
            ax.set_xticks((0,240,960,1920))
            ax.spines[["top","right"]].set_visible(False)
            if row==1:
                ax.set_xlabel("Source optimizer step")
    axes[0,0].legend(loc="best",fontsize=8,frameon=False)
    svg_output=output.suffix.lower()==".svg"
    fig.savefig(output,metadata={"Date":None} if svg_output else None)
    plt.close(fig)
    if svg_output:
        svg=output.read_text(encoding="utf-8")
        output.write_text("\n".join(line.rstrip() for line in svg.splitlines())+"\n",encoding="utf-8")


def build(root,figure):
    absolute=load(root/"summary.csv")
    differences=load(root/"difference_summary.csv")
    fits=load(root/"training_manifest.csv")
    probe=load(root/"probe_comparison.csv")
    parts=["# Fixed 1,920-step source budget", "",
           "Public comparisons share the archived grids and scoring permissions. SMD is an equal-device mean over 28 machines.",
           "", "## Public Z on the shared score grid","",
           public_table([r for r in absolute if r["panel"]=="public_common"]),
           "", "## Paired public contrasts", "",
           contrasts([r for r in differences if r["panel"]=="public_common"]),
           "", "## Isolated Z contrasts from public score slices", "",
           "This panel compares frozen source weights on the same numeric input footprints.", "",
           contrasts([r for r in differences if r["panel"]=="isolated_Z"]),
           "", "## Source validation selection", "",
           table(["Fold","Arm","New updates","Selected step","Copy at 240","Selected copy","Terminal copy"],
                 [[r["fold"],SHORT[r["arm"]],r["added_updates"],r["selected_step"],num(r["copy_240"]),
                   num(r["selected_copy"]),num(r["terminal_copy"])] for r in fits]),
           "", "## Fixed relative-shift and amplitude probes", "",
           table(["Domain","Arm","Budget","Paired ticks","Shift vs clean AUC","Amplitude vs clean AUC",
                  "Shift vs amplitude AUC"],
                 [[DOMAINS[r["dataset"]],SHORT[r["arm"]],r["source_budget"],r["points"],
                   *(num(r[k]) for k in ("lag_vs_clean_AUC","amplitude_vs_clean_AUC","lag_vs_amplitude_AUC"))]
                  for r in probe]), ""]
    (root/"TABLES.md").write_text("\n".join(parts),encoding="utf-8")
    curve_figure(load(root/"source_select_curves.csv"),figure)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    build(a.evidence,a.figure)
