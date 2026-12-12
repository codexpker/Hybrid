"""Render the 174 mm journal layouts from the reviewed, full-precision records."""
from pathlib import Path
import re
import subprocess
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PAPER = HERE/"manuscript/next_generation_20261115"
ROOT = HERE/"docs/experiments/lag_masked/range_restoration"
REF = PAPER/"templates/Detection-Tables.tex"
METRICS = ["AP","ROC_AUC","VUS_PR","VUS_ROC"]
DOMAINS = ["PSM","SWaT","SMD"]


def csv(name):
    return pd.read_csv(ROOT/name,float_precision="round_trip")


def measurements(t, method, setting, init="Source", panel=None, domains=DOMAINS):
    f=t[(t.method==method)&(t.setting==setting)]
    if init:
        f=f[f.initialization==init]
    if panel:
        f=f[f.panel==panel]
    x=f.set_index("domain",verify_integrity=True).loc[domains,METRICS].to_numpy().ravel()
    assert np.isfinite(x).all()
    return x


def payload(frames):
    a,b,c=[frames[k] for k in (1,2,3)]
    # Order follows the named blocks of the editable template.
    t1=[(None,measurements(a,name,"Frozen",None)) for name in ("DADA","TimeRCD","TimeRadar")]
    t1.extend((None,measurements(a,name,"Normal",None)) for name in
              ("PCA","GDN","TranAD","Anomaly Transformer","LEFT"))
    for use,init,group in [("Z","Source","Frozen after shared normal-source training"),
                           ("N","Random",None),("N","Source",None)]:
        t1.extend((use+init,measurements(a,name,use,init,group)) for name in ("MMA","Ours"))
    t1.extend([(None,measurements(a,"CATCH","Normal",None)),
               (None,measurements(a,"Ours","Z",panel="CATCH coverage intersection"))])
    skab=csv("factorial/skab/summary.csv").set_index("estimate")
    t1.extend(("SKAB",skab.loc[k,METRICS].to_numpy()) for k in ("A","sync_time","C"))
    t2=[]
    support="Fixed-event support and matched references"
    for setting,init,group in [("Z","Source","Mixed target learning"),("S","Source","Mixed target learning"),
                            ("U","Source","Mixed target learning"),("N","Source",None),("N","Random",None),
                            ("Support","Source",support),("F","Source",support),("F","Random",support)]:
        t2.extend((setting+init,measurements(b,name,setting,init,group)) for name in ("MMA","Ours"))
    for name in ("MMA","Ours"):
        t2.append(("Ten",np.concatenate([measurements(b,name,k,"Source",support,["SMD"]) for k in "ZSU"])))
    t3=[("structure",measurements(c,"MMA" if k=="Backbone" else "Ours",k,"MMA")) for k in
        ["Backbone","Additive read","Fourier","Self only","Group mean","L2 norm","LayerNorm",
         "Sync. time","Time","Zero lag","Full read"]]
    arms=["A","group_mean","C"]
    mech=csv("u_repeats/tables/table3_mechanisms.csv").query("unit=='system'")
    for tag in ("propagated-clean","violation-propagated","propagated-clean","delay-propagated","weak-clean"):
        scenario="platform" if len(t3)<13 else "short_response"
        q=mech[(mech.scenario==scenario)&(mech.comparison==tag)].set_index("arm")
        t3.append((None,q.loc[arms,["AUC","AUC_sd"]].to_numpy().ravel()))
    timing=csv("propagation_timing/sealed/summary.csv")
    for bank in ("sealed_warmup_discarded","same_process_repeat"):
        t3.append((None,timing[timing.bank==bank].groupby("arm").system_balanced.mean().loc[arms].to_numpy()))
    return [t1,t2,t3]


def render(frames):
    text=REF.read_text(encoding="utf8")
    macros=text.split("% Shared table formatting\n")[1].split("% End of shared")[0]
    blocks=re.findall(r"\\begin\{table\*\}.*?\\end\{table\*\}",text,flags=re.S)
    assert len(blocks)==3
    outputs=[]
    for number,(block,rows) in enumerate(zip(blocks,payload(frames),strict=True),1):
        j=0
        lines=[]
        for line in block.splitlines()[1:-1]:
            if " & " in line and re.search(r"\b[01]\.\d{4}\b",line):
                comp,x=rows[j]
                peers=[z for g,z in rows if g==comp] if comp else []
                prefix,rest=line.split(" & ",1)
                if number==2 and not line.startswith(r"\multicolumn") or number==1 and len(x)==12:
                    name,rest=rest.split(" & ",1)
                    prefix+=" & "+name
                # Check the editorial sample's numeric order, never take its values as inputs.
                sample=re.findall(r"\b[01]\.\d{4}\b",rest)
                values=[f"{v:.4f}" for v in x]
                assert sample==values,(prefix,values,sample)
                if peers:
                    values=[r"\textbf{"+v+"}" if float(v)==max(round(float(z[i]),4) for z in peers)
                            and len({round(float(z[i]),4) for z in peers})>1 else v for i,v in enumerate(values)]
                if number==3 and 11<=j<16:
                    values=[a+r" $\pm$ "+b for a,b in zip(values[::2],values[1::2])]
                line=prefix+" & "+" & ".join(values)+r" \\"
                j+=1
            lines.append(line)
        assert j==len(rows)
        s="\n".join(lines).replace(r"\caption{",r"\captionof{table}{")
        s=s.replace("higher displayed mean in a matched pair","higher displayed mean in each matched pair")
        s=s.replace("Bold compares methods", "Bold compares displayed means")
        s=s.replace("same generator, each with 96 base records across", "same generator, each with 96 base records per condition across")
        s=s.replace("Independent redraw","Same-process redraw").replace("independent redraw","same-process redraw")
        s=s.replace("Frozen source &", "Frozen source (Z) &").replace("Source continuation &","Source continuation (S) &")
        s=s.replace("Mixed unlabeled &","Mixed unlabeled (U) &").replace("One event, pretrained &","One event (F), pretrained &")
        s=s.replace("Normal target training without source replay","Normal target training (N) without source replay")
        outputs.append("\\par\\begingroup\n"+s+"\n\\par\\endgroup\n")
    return macros,outputs



def as_markdown(block, number):
    """Use exactly the same panels, order, decimals and emphasis as the article."""
    title = re.search(r"\\captionof\{table\}\{([^}]*)\}", block)[1]
    lines = [f"**Table {number}. {title}**", ""]
    def plain(s):
        s = re.sub(r"\\multicolumn\{\d+\}\{@\{\}l\}\{([^{}]+)\}",r"\1",s)
        s = re.sub(r"\\textbf\{([^{}]+)\}",r"**\1**",s)
        return s.replace(r"$\pm$","±").replace(r"$0.35\sigma$","0.35σ").replace(r"$L_2$","L₂")
    for s in block.splitlines():
        if s.startswith(r"\tsadnotes{"):
            lines.extend(["",plain(s[11:-1]),""])
        topic = re.search(r"\\textit\{([^}]+)\}",s)
        if topic:
            lines.extend(["",f"*{topic[1]}*",""])
            if "SKAB" in s:
                cols = ["Method",*METRICS]
            elif "Controlled tests" in s:
                cols = ["Contrast","MMA","Group mean","Full model"]
            else:
                groups = ["Z","S","U"] if "SMD only" in s else DOMAINS
                cols = {1:["Method","Scoring"],2:["Training condition","Method"],3:["Reconstruction model"]}[number]
                if "SMD only" in s:
                    cols = ["Method"]
                cols += [d+" "+k.replace("_","-") for d in groups for k in METRICS]
            lines += ["| "+" | ".join(cols)+" |","|"+"---|"*len(cols)]
        if " & " in s and re.search(r"\b[01]\.\d{4}\b",s):
            cells = plain(s.rstrip("\\ ")).split(" & ")
            assert len(cells)==len(cols),s
            lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines).strip()



def write_tables(out,frames,preview=False):
    out.mkdir(parents=True,exist_ok=True)
    macros,blocks=render(frames)
    (out/"format.tex").write_text(macros,encoding="utf8")
    for i,s in enumerate(blocks,1):
        (out/f"table{i}.md").write_text(as_markdown(s,i)+"\n",encoding="utf8")
        (out/f"table{i}.tex").write_text(s,encoding="utf8")
    if preview:
        tex=r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=18mm]{geometry}
\usepackage{booktabs,graphicx,caption,microtype}
\captionsetup[table]{hypcap=false,font=small,labelfont=bf,labelsep=period,singlelinecheck=false,justification=raggedright,skip=5pt}
\input{format.tex}
\begin{document}
\input{table1.tex}\clearpage
\input{table2.tex}\clearpage
\input{table3.tex}
\end{document}
"""
        (out/"main_tables.tex").write_text(tex,encoding="utf8")
        subprocess.run(["tectonic","main_tables.tex"],cwd=out,check=True)
