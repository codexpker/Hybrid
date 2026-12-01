"""Build development comparisons from published measurements, matching domain and axis."""
import csv
from pathlib import Path
import sys

METRICS=("AP","ROC_AUC","VUS_PR","VUS_ROC")


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def one(rows,**fields):
    result,=[r for r in rows if all(r[k]==v for k,v in fields.items())]
    return result


def build(out):
    diag=out/"diagnostics"
    old=read(out.parent/"unified_lag/metrics.csv")
    revised=read(out/"metrics.csv")
    header="| Method or component | PSM AP | ROC-AUC | VUS-PR | VUS-ROC | SWaT AP | ROC-AUC | VUS-PR | VUS-ROC |"
    def cell(label,records,compare=None):
        values=[]
        for i,row in enumerate(records):
            assert row["domain"]==("PSM","SWAT")[i]
            if compare:
                base=compare[i]
                assert all(row[k]==base[k] for k in ("domain","panel","start","stop","points"))
            for k in METRICS:
                val=float(row[k])-(float(compare[i][k]) if compare else 0)
                values.append(f"{val:+.6f}" if compare else f"{val:.6f}")
        return "| "+label+" | "+" | ".join(values)+" |"
    def select(rows,**kw):
        return [one(rows,domain=d,**kw) for d in ("PSM","SWAT")]
    md=["# History-selected cross-variable edges", "",
        "One fixed source seed. Each difference is calculated within one domain and one endpoint axis. All values are in raw metric units."]
    for panel in ("public","query"):
        md+=["",f"## {panel.capitalize()} Z and fixed-weight decomposition","",header,"|---|"+"---:|"*8]
        for phase,label in (("old","Original weights and readout"),("fixed","Original weights, past-selected edges"),
                            ("refit","Refitted weights, past-selected edges")):
            table=read(diag/f"components_{phase}.csv")
            for coordinate in ("native_V","candidate_V","relation","S"):
                if phase!="old" and coordinate=="native_V":
                    continue
                md.append(cell(f"{label} · {coordinate}",select(table,panel=panel,component=coordinate)))
        states=[select(read(diag/f"components_{p}.csv"),panel=panel,component="S") for p in ("old","fixed","refit")]
        for label,i,j in (("Readout replacement − original",1,0),("Refit − readout replacement",2,1)):
            md.append(cell(label,states[i],states[j]))
    md+=["","## Isolated QUERY adaptation","",header,"|---|"+"---:|"*8]
    for a,m,label in (("native","Z","Native Z"),("native","U","Native U"),("native","F","Native F"),
                 ("unified","Z","Revised Z"),("unified","U","Revised U"),("unified","F","Revised F"),
                 ("unified","normal","Revised normal-support continuation"),("initial","F","Revised official-start F")):
        md.append(cell(label,select(revised,arm=a,mode=m,panel="query")))
    for m in ("Z","U","F"):
        new=select(revised,arm="unified",mode=m,panel="query")
        for label,base in [("original model",select(old,arm="unified",mode=m,panel="query")),
                           ("native",select(revised,arm="native",mode=m,panel="query"))]:
            md.append(cell(f"Revised {m} − {label} {m}",new,base))
        if m!="Z":
            md.append(cell(f"Revised {m} − revised Z",new,select(revised,arm="unified",mode="Z",panel="query")))
    f=select(revised,arm="unified",mode="F",panel="query")
    md.extend([cell("F − normal support",f,select(revised,arm="unified",mode="normal",panel="query")),
               cell("F − official-start F",f,select(revised,arm="initial",mode="F",panel="query"))])
    probes=read(diag/"probe_fixed.csv")+read(diag/"probe_refit.csv")
    md+=["","## Known generating delay against energy-matched common edit","",
         "| Bank | Width | Delay | Records | Old cross AUC | Fixed cross AUC | Refit cross AUC | Old S AUC | Fixed S AUC | Refit S AUC |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for bank,width,lag in sorted({(r["bank"],r["width"],r["lag"]) for r in probes}):
        cells=[]
        for metric in ("cross","S"):
            for arm in ("old","fixed","refit"):
                row=one(probes,bank=bank,width=width,lag=lag,arm=arm,coordinate=metric,positive="cross_shift",control="energy_common")
                cells.append(f"{float(row['auc']):.4f}")
        md.append("| "+" | ".join([bank,width,lag,row["n"]]+cells)+" |")
    md+=["","The development draws and fresh draws are distinct. Each positive and matched control share a generated record. The target domains have historical development exposure.",
         "Public and isolated QUERY tables retain their original denominators. The native vs revised comparison concerns complete methods; component rows keep the model fixed.",
         "[Full precision pairs](paired.csv) · [Component results](diagnostics/components_refit.csv) · [Support gradient diagnostics](diagnostics/support_refit.csv) · [Weak, self and cross responses against clean and matched controls](diagnostics/probe_refit.csv)"]
    (out/"TABLES.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    build(Path(sys.argv[1]))
