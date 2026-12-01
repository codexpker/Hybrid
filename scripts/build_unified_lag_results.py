"""Create method-first tables directly from frozen numerical banks and receipts."""
import argparse
import csv
from pathlib import Path
from statistics import mean


METRICS=("AP","ROC_AUC","VUS_PR","VUS_ROC")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def build(folder, archived):
    data=read(folder/"metrics.csv")
    external=read(archived)
    pairs=read(folder/"paired.csv")
    domains=("PSM","SWAT")
    def line(label,left,right):
        values=[*left,*right]
        return "| "+label+" | "+" | ".join("NA" if v is None else f"{float(v):.6f}" for v in values)+" |"
    def columns():
        return ["| Method | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def row(label, table, condition):
        cells=[]
        for d in domains:
            selected=[r for r in table if condition(r,d)]
            cells.append([mean(float(r[k]) for r in selected) if selected else None for k in METRICS])
        return line(label,*cells)
    md=["# Unified-source TimeRadar development results","",
        "One project seed and one TEP plus HAI source model across both target domains. Absolute metrics and paired differences are in original 0–1 units. All four metrics use the same points within each domain and panel.","",
        "## Public causal endpoints and contextual baselines","",*columns()]
    for a,name in (("unified","Unified local lag reference"),("native","Matched native source training")):
        md.append(row(name,data,lambda r,d:r["domain"]==d and r["arm"]==a and r["panel"]=="public"))
    for a in ("official","LEFT","DADA","TimeRCD","CATCH","PCA","Level deviation"):
        for d in domains:
            own=next(r for r in data if r["domain"]==d and r["panel"]=="public")
            for r in external:
                if r["entity"]==d and r["arm"]==a and r["stage"]=="archive" and r["panel"]=="public":
                    assert [int(r[k]) for k in ("start","stop","points")]==[int(own[k]) for k in ("start","stop","points")]
        md.append(row("Official TimeRadar" if a=="official" else a,external,
                  lambda r,d:r["entity"]==d and r["arm"]==a and r["stage"]=="archive" and r["panel"]=="public"))
    md+=["","The published baseline rows use the archived context, scaling and target-training permissions. CATCH is averaged over its archived seeds. Missing coverage is NA. The native control uses only official order estimation and decoder continuation. LEFT and other offline methods can use the containing window before making earlier points available. [External inputs, seeds and permission per row](../timeradar_history_formal/entity.csv)","",
         "## Independent target use on the isolated QUERY suffix","",*columns()]
    for a,m,name in (("native","Z","Native Z"),("unified","Z","Unified Z"),
              ("native","U","Native U"),("unified","U","Unified U"),
              ("native","F","Native F"),("unified","F","Unified F"),
              ("unified","normal","Unified normal-support continuation"),
              ("initial","F","Unified F without project source training")):
        md.append(row(name,data,lambda r,d:r["domain"]==d and r["arm"]==a and r["mode"]==m and r["panel"]=="query"))
    md+=["","## Within-axis paired effects","",*columns()]
    for panel,left,right in dict.fromkeys((r["panel"],r["left"],r["right"]) for r in pairs):
        md.append(row(f"{panel} {left} − {right}",pairs,
                  lambda r,d:r["domain"]==d and (r["panel"],r["left"],r["right"])==(panel,left,right)))
    md+=["","[Full precision and bank identities](metrics.csv) · [Full-precision differences](paired.csv) · [Simulation endpoints](probe/points.csv) · [Controlled comparisons](probe/summary.csv) · [Acquisition and reproduction](REPRODUCTION.md)"]
    (folder/"TABLES.md").write_text("\n".join(md)+"\n",encoding="utf-8")


def draw(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs=read(folder/"paired.csv")
    loc=read(folder/"probe/localization.csv")
    fig,(left,right)=plt.subplots(1,2,figsize=(9.5,3.5),layout="constrained")
    for domain,offset,color in (("PSM",-.14,"#2475A2"),("SWAT",.14,"#B65730")):
        values=[]
        for mode,panel in (("Z","public"),("U","query"),("F","query")):
            r,=[r for r in pairs if r["domain"]==domain and r["panel"]==panel
                and r["left"]=="unified_"+mode and r["right"]=="native_"+mode]
            values.append(float(r["AP"])*100)
        left.bar([i+offset for i in range(3)],values,width=.26,color=color,
                 label="SWaT" if domain=="SWAT" else domain)
    left.axhline(0,color="#454545",lw=.8)
    left.set(xticks=range(3),xticklabels=["Public Z","QUERY U","QUERY F"],
             ylabel="AP difference (percentage points)",title="Unified model minus matched native")
    left.legend(frameon=False)
    for width,marker,color in (("25","o","#2475A2"),("31","x","#B65730")):
        auc=[]
        for coordinate in ("known_generator_pairs","cross4","score"):
            r,=[r for r in loc if r["width"]==width and r["coordinate"]==coordinate and r["control"]=="energy_common"]
            auc.append(float(r["auc"]))
        right.plot(range(3),auc,marker=marker,color=color,label=width+" variables",lw=1.1)
    right.axhline(.5,ls="--",color="#656565",lw=.8)
    right.set(xticks=range(3),xticklabels=["Known pairs","Pooled lag 4","Final score"],
              ylim=(0,1.06),ylabel="ROC-AUC",title="Relative versus matched common shift")
    right.legend(frameon=False)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(folder/"development.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--archive",type=Path,default=Path("docs/experiments/timeradar_history_formal/entity.csv"))
    p.add_argument("--figure",action="store_true")
    a=p.parse_args()
    build(a.folder,a.archive)
    if a.figure:
        draw(a.folder)
