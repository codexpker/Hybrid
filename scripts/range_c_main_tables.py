"""Publication tables built from full-precision, axis-specific result registries."""
from pathlib import Path
import argparse
import subprocess

import pandas as pd
from range_c_paper_supplement import collect
from range_c_left_tables import panels as left_panels

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs/experiments/lag_masked/range_restoration/u_repeats/tables"
DOMAINS = ("PSM", "SWaT", "SMD")
METRICS = ("AP", "ROC_AUC", "VUS_PR", "VUS_ROC")
HEADERS = ("AP", "ROC-AUC", "VUS-PR", "VUS-ROC")
METHODS = {
    "Complete MMA, matched eval training": "MMA",
    "Complete range-restored reading": "Ours",
    "TimeRadar (official pretrained)": "TimeRadar",
    "Additive reading": "Additive read",
    "Range, fixed time": "Fixed time",
    "Range, fixed Fourier": "Fixed Fourier",
    "Range, own variable": "Self only",
    "Range, zero lag": "Zero lag",
    "Range restored, group-mean values": "Group mean",
}


def read(name):
    return pd.read_csv(TABLES / f"{name}.csv", float_precision="round_trip")


def publication_panels():
    public = read("table1_original")
    public["domain"] = public.domain.replace({"SWAT": "SWaT"})
    public["method"] = public.model.replace(METHODS)
    structure = public[public.model.isin(set(METHODS) - {"TimeRadar (official pretrained)"})].copy()
    original = public[public.method.isin(["LEFT", "PCA", "TimeRadar", "TimeRCD", "DADA"] ) |
                      public.method.isin(["MMA", "Ours"])].copy()
    original["panel"] = original.method.map({
        "LEFT": "Target-normal training", "PCA": "Target-normal training",
        "TimeRadar": "External pretrained, frozen", "TimeRCD": "External pretrained, frozen",
        "DADA": "External pretrained, frozen", "MMA": "Project multi-source, frozen",
        "Ours": "Project multi-source, frozen",
    })
    # Keep the historical project MMA normal rows with their actual training permission.
    legacy = public[public.model.eq("Complete MMA (project protocol)") &
                    public["mode"].isin(["N", "scratch_N"])].copy()
    legacy["panel"] = "Archived project target-normal training with source replay"
    legacy["method"] = legacy["mode"].map({"N": "MMA (source init.)", "scratch_N": "MMA (random init.)"})
    catch = read("table1_CATCH_common")
    catch["domain"] = catch.domain.replace({"SWAT": "SWaT"})
    catch = catch[catch.model.isin(["Complete range-restored reading", "CATCH"])].copy()
    catch["method"] = catch.model.replace(METHODS)
    catch["panel"] = "CATCH coverage intersection"
    first = pd.concat([original, legacy, catch], ignore_index=True)
    zsu = read("table2_original").copy()
    zsu["panel"] = "Isolated QUERY, three training seeds"
    few = read("table2_query_seed2025").query("arm in ['A','C'] and cohort != 'SMD28'").copy()
    few["domain"] = few.cohort.replace({"SMD10": "SMD"})
    few["panel"] = "Fixed support cohort, seed 2025"
    few["training_seeds"] = 1
    second = pd.concat([zsu, few], ignore_index=True)
    second["domain"] = second.domain.replace({"SWAT": "SWaT"})
    second["method"] = second.arm.map({"A":"MMA", "C":"Ours"}) + " " + second["mode"].replace(
        {"normal_support":"normal support", "scratch_F":"random-init F", "N":"N with replay"})
    structure["panel"] = "Matched source runs, original public axis"
    order = ["MMA", "Additive read", "Fixed time", "Fixed Fourier", "Self only",
             "Zero lag", "Group mean", "Ours"]
    structure = structure.sort_values("method", key=lambda s:s.map(order.index))
    assert len(structure) == 24
    expected = {"A": [0.572026,0.781505,0.535337], "C": [0.519802,0.774182,0.584506]}
    for arm, values in expected.items():
        actual = second[(second.panel == "Fixed support cohort, seed 2025") &
                        (second.arm == arm) & (second["mode"] == "F")].set_index("domain").AP
        assert [round(actual[k],6) for k in DOMAINS] == values
    new_public,new_query,_ = collect()
    first=pd.concat([first,pd.DataFrame(new_public)],ignore_index=True)
    second=pd.concat([second,pd.DataFrame(new_query)],ignore_index=True)
    left=left_panels()
    if not left.empty:
        second=pd.concat([second,left],ignore_index=True)
    return first, second, structure


NOTES = (
    "All metrics increase with performance. Main-axis ranks are within each permission panel; the CATCH panel uses its own intersection. PSM and SWaT each contribute one entity, SMD 28. Mean and sample SD appear where repeated. Window, score availability and scaling permissions are given in the full-precision CSV and the manuscript.",
    "All scores use isolated QUERY. Main Z/S/U uses three seeds and all 28 SMD devices; F panels use the ten predetermined eligible SMD devices. New repeated panels appear only with complete cohort coverage. The archived N diagnostic includes source replay, while the target-only initialization factorial has none. The separate LEFT panel is seed 2025 on common time indices; its retrospective W192 scores can arrive 191 samples after a point, and its source pools, model widths and exposure differ. All entries and denominators are recorded in the long CSV.",
    "Each entry is the mean and sample SD across three paired training seeds with the same source optimizer, inputs and scoring. SMD aggregates all 28 devices equally within each seed. Matched differences and per-device results are stored with the source registries.",
)
TITLES = ("Public comparison by training permission", "Target adaptation on isolated QUERY",
          "Absolute structural ablations")


def display(panel, wrapped=None):
    rows = []
    ranks = {}
    for domain in DOMAINS:
        for m in METRICS:
            ranks[domain,m] = sorted({round(v,4) for v in panel[panel.domain.eq(domain)][m].dropna()}, reverse=True)
    for name,g in panel.groupby("method",sort=False):
        vals = []
        indexed = g.set_index("domain",verify_integrity=True)
        for domain in DOMAINS:
            for m in METRICS:
                if domain not in indexed.index or pd.isna(indexed.loc[domain,m]):
                    vals.append("—")
                    continue
                v = indexed.loc[domain,m]
                sd = indexed.loc[domain,m+"_sd"] if m+"_sd" in indexed else float("nan")
                val = f"{v:.4f}" + (f" ± {sd:.4f}" if pd.notna(sd) else "")
                rank = ranks[domain,m].index(round(v,4))
                vals.append(wrapped(val,rank) if wrapped else val)
        rows.append([name,*vals])
    return rows


def markdown(frame, i):
    parts = [f"**Table {i}. {TITLES[i-1]}.**", NOTES[i-1]]
    headers = ["Method"] + [f"{d} {m}" for d in DOMAINS for m in HEADERS]
    for name, panel in frame.groupby("panel",sort=False):
        rows = display(panel, lambda v,n:f"**{v}**" if n==0 else f"<u>{v}</u>" if n==1 else v)
        parts += [f"**{name}**", pd.DataFrame(rows,columns=headers).to_markdown(index=False,disable_numparse=True)]
    return "\n\n".join(parts) + "\n"


def latex(frame, i):
    lines = [r"\begin{center}", rf"\textbf{{Table {i}. {TITLES[i-1]}.}}\\[5pt]",
             r"\setlength{\tabcolsep}{3pt}\normalsize",
             r"\resizebox{\linewidth}{!}{\begin{tabular}{l*{12}{c}}", r"\toprule",
             r"& \multicolumn{4}{c}{PSM} & \multicolumn{4}{c}{SWaT} & \multicolumn{4}{c}{SMD}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
             "Method & " + " & ".join(HEADERS*3) + r"\\", r"\midrule"]
    def style(v,n):
        v = v.replace("±",r"\(\pm\)")
        return rf"\textbf{{{v}}}" if n == 0 else rf"\underline{{{v}}}" if n == 1 else v
    for name,panel in frame.groupby("panel",sort=False):
        lines.append(rf"\multicolumn{{13}}{{l}}{{\textbf{{{name}}}}}\\")
        for row in display(panel,style):
            lines.append(" & ".join(row).replace("—","--") + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}}\par\smallskip",
              rf"\parbox{{0.95\linewidth}}{{{NOTES[i-1]} Best entries are bold; second-best distinct entries are underlined; ties use displayed means.}}",
              r"\end{center}"]
    return "\n".join(lines)+"\n"


def build(output, pdf=False):
    output.mkdir(parents=True,exist_ok=True)
    for i,frame in enumerate(publication_panels(),1):
        stem = output/f"table{i}"
        frame.to_csv(stem.with_name(stem.name+"_long.csv"),index=False)
        keyed = frame.set_index(["panel","method","domain"],verify_integrity=True)
        measures = keyed[list(METRICS)].unstack("domain").swaplevel(axis=1)
        grouped = measures.reindex(columns=pd.MultiIndex.from_product([DOMAINS, METRICS]))
        grouped.reindex(keyed.index.droplevel("domain").unique()).to_csv(stem.with_suffix(".csv"))
        stem.with_suffix(".md").write_text(markdown(frame,i),encoding="utf-8")
        stem.with_suffix(".tex").write_text(latex(frame,i),encoding="utf-8")
    if pdf:
        document = r"\documentclass{article}\usepackage[a3paper,landscape,margin=25mm]{geometry}\usepackage{booktabs,graphicx}\begin{document}" + "\n"
        document += "\n\\clearpage\n".join(rf"\input{{table{i}.tex}}" for i in (1,2,3)) + "\n\\end{document}\n"
        (output/"main_tables.tex").write_text(document,encoding="utf-8")
        subprocess.run(["tectonic","main_tables.tex"],cwd=output,check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pdf",action="store_true")
    args = parser.parse_args()
    build(args.output,args.pdf)
