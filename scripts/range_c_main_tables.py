"""Publication tables built from full-precision, axis-specific result registries."""
from pathlib import Path
import argparse
import subprocess

import pandas as pd
from range_c_paper_supplement import collect
from range_postread import extend
from range_factorial import extend as with_factorial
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


def _source_panels():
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
    structure = with_factorial(extend(structure))
    order = ["MMA", "Additive read", "Sync. time", "Fixed time", "Fixed Fourier", "Self only",
             "Zero lag", "Group mean", "L2 norm", "LayerNorm", "Ours"]
    structure = structure.sort_values("method", key=lambda s:s.map(order.index))
    assert len(structure) == 33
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



NOTES = {
    1: "Higher is better for all four metrics. MMA and Ours average three training repetitions. LEFT, Anomaly Transformer, GDN and TranAD have one run. PCA is deterministic and frozen external methods use their released weights. CATCH has three repetitions on PSM and one on each other dataset. The CATCH comparison uses its own intersection. SMD averages 28 devices within each repetition. Full-precision means, sample standard deviations, context and availability accompany the table.",
    2: "Results average three matched training repetitions on the isolated query interval. Z, S and U use all 28 SMD devices in the mixed-learning panel and the same ten eligible devices as F in the fixed-event panel. Normal training uses all 28 devices, with identical target exposure for both initializations. The labeled support event stays fixed across repetitions. A dash denotes an unavailable complete cohort. Sample standard deviations and device-level pairs accompany the table.",
    3: "All configurations use three matched source runs, the same pretrained backbone within a run and the same public time indices. SMD averages its 28 devices before averaging training repetitions. Full-precision means, sample standard deviations and paired contrasts accompany the table.",
    "B1": "One development repetition, with the original support events and ten eligible SMD devices. The normal training diagnostic with source replay is available on SWaT. Its permission differs from the target-only normal training in Table 2.",
    "B2": "One training repetition for each method. The time indices agree within each device. LEFT scores are retrospective by up to 191 samples and its width-specific networks have different source pools and exposures. SMD uses all 28 devices on the per-device intersection.",
}
TITLES = {
    1: "Public detection by training permission",
    2: "Target learning on the isolated query interval",
    3: "Absolute performance of structural ablations",
    "B1": "Fixed support and normal training with replay in one repetition",
    "B2": "External adaptation on common query indices",
}
PANEL_NAMES = {
    "Project multi-source, frozen": "Frozen after shared normal-source training",
    "External pretrained, frozen": "Frozen external checkpoints",
    "Target-normal training": "External methods trained on target normals",
    "Project target-only normal FIT, three seeds": "Target-only normal training",
    "Isolated QUERY, three training seeds": "Mixed target learning",
    "Fixed event cohort, three training seeds": "Fixed-event support and matched references",
    "Matched source runs, original public axis": "Matched source training",
    "Fixed support cohort, seed 2025": "Fixed-event cohort",
    "Archived LEFT common QUERY indices, seed 2025": "Common retrospective coverage",
    "Archived project target-normal training with source replay": "Normal training with source replay",
}
META = ["method", "setting", "initialization"]
LABELS = ["Method", "Setting", "Initialization"]
STRUCTURE = {"Sync. time":"Sync. time", "L2 norm":"L2 norm", "LayerNorm":"LayerNorm", "MMA": "Backbone", "Additive read": "Additive read", "Fixed time": "Time",
             "Fixed Fourier": "Fourier", "Self only": "Self only", "Zero lag": "Zero lag",
             "Group mean": "Group mean", "Ours": "Full read"}


def identities(label, panel, number):
    if number == 3:
        return ("MMA" if label == "MMA" else "Ours", STRUCTURE[label], "MMA")
    if panel.startswith("External pretrained"):
        return label, "Frozen", "Released"
    if panel == "Target-normal training" or label == "CATCH":
        return label, "Normal", "n/a" if label == "PCA" else "Random"
    name, _, suffix = label.partition(" ")
    settings = {
        "": ("Z", "Source"), "Z": ("Z", "Source"), "S": ("S", "Source"),
        "U": ("U", "Source"), "F": ("F", "Source"),
        "normal support": ("Support", "Source"), "random-init F": ("F", "Random"),
        "(random init.)": ("N", "Random"), "(source init.)": ("N", "Source"),
        "multi-source Z": ("Z", "Source"), "source-replay U": ("U + replay", "Source"),
        "target U": ("U only", "Source"), "N with replay": ("N + replay", "Source"),
    }
    setting, initialization = settings[suffix]
    return name, setting, initialization


def format_panel(frame, number):
    frame = frame.copy()
    if "devices" in frame:
        frame["entities"] = frame.entities.combine_first(frame.devices)
    if number in (2, "B1"):
        frame["context"] = frame.context.fillna("W192/P16; five masks")
        frame["availability"] = frame.availability.fillna("Window endpoint")
        frame["scaling"] = frame.scaling.fillna("Protocol target-normal scaling")
    frame["record_label"] = frame.method
    frame[META] = [identities(r.method, r.panel, number) for r in frame.itertuples()]
    frame["panel"] = frame.panel.replace(PANEL_NAMES)
    if number == 2:
        order = {"Z": 0, "S": 1, "U": 2, "Support": 3, "F": 4, "N": 5}
        frame = frame.sort_values(["panel", "method", "setting", "initialization"],
            key=lambda v: v.map(order) if v.name == "setting" else (
                v.map({"Source": 0, "Random": 1}) if v.name == "initialization" else v),
            kind="stable")
        panels = ["Mixed target learning", "Target-only normal training", "Fixed-event support and matched references"]
        frame = pd.concat([frame[frame.panel == panel] for panel in panels])
    frame.set_index(["panel", *META, "domain"], verify_integrity=True)
    return frame


def paper_frames():
    first, second, structure = _source_panels()
    support = second.panel.eq("Fixed support cohort, seed 2025")
    external = second.panel.str.startswith("Archived LEFT")
    return {1: format_panel(first, 1), 2: format_panel(second[~support & ~external], 2),
            3: format_panel(structure, 3), "B1": format_panel(second[support], "B1"),
            "B2": format_panel(second[external], "B2")}


def publication_panels():
    frames = paper_frames()
    return tuple(frames[i] for i in (1, 2, 3))


def display(panel, style):
    label = panel.panel.iat[0]
    structural = label == "Matched source training"
    matched = label in ("Mixed target learning", "Target-only normal training",
                        "Fixed-event support and matched references",
                        "Frozen after shared normal-source training")
    rows = []
    for key, group in panel.groupby(META, sort=False):
        compare = panel if structural else panel[(panel.setting==key[1]) & (panel.initialization==key[2])]
        ranks = {(domain,m):sorted({round(v,4) for v in compare.loc[compare.domain.eq(domain),m].dropna()},
                                  reverse=True) for domain in DOMAINS for m in METRICS}
        indexed = group.set_index("domain", verify_integrity=True)
        values = []
        for domain in DOMAINS:
            for m in METRICS:
                v = indexed.loc[domain, m] if domain in indexed.index else float("nan")
                values.append(style(f"{v:.4f}", ranks[domain, m].index(round(v, 4)) if structural or matched else -1) if pd.notna(v) else "—")
        rows.append([*key, *values])
    return rows


def note(frame, number):
    value = NOTES[number]
    if number == 2 and all(g.domain.nunique() == 3 for _,g in frame.groupby(["panel", *META])):
        value = value.replace(" A dash denotes an unavailable complete cohort.", "")
    if number in (1,2):
        return value + " Bold and underline mark the best and second distinct displayed means only for MMA and Ours at matched permissions and initialization."
    if number == 3:
        return value + " Bold and underline mark the best and second distinct displayed means per column."
    return value


def markdown(frame, number):
    parts = [f"**Table {number}. {TITLES[number]}.**"]
    headers = [*LABELS, *[f"{d} {m}" for d in DOMAINS for m in HEADERS]]
    for name, panel in frame.groupby("panel", sort=False):
        rows = display(panel, lambda v,n: f"**{v}**" if n == 0 else f"<u>{v}</u>" if n == 1 else v)
        parts += [f"**{name}**", pd.DataFrame(rows, columns=headers).to_markdown(index=False, disable_numparse=True)]
    parts.append(note(frame, number))
    return "\n\n".join(parts) + "\n"


def latex(frame, number):
    # Short metric headings keep 12 results and the three identity columns at
    # manuscript text width. Panel labels repeat on a page break.
    lines = [
             r"\begingroup\centering\fontsize{7.4}{9.2}\selectfont",
             r"\setlength{\tabcolsep}{1.1pt}\renewcommand{\arraystretch}{1.08}",
             r"\begin{longtable}{@{}lll*{12}{r}@{}}"]
    header = [r"\toprule",
              r"&&& \multicolumn{4}{c}{PSM} & \multicolumn{4}{c}{SWaT} & \multicolumn{4}{c}{SMD}\\",
              r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(lr){12-15}",
              "Method & Setting & Init. & " + " & ".join(["AP","ROC","V-PR","V-ROC"]*3) + r"\\",r"\midrule"]
    title = rf"\multicolumn{{15}}{{@{{}}l}}{{\normalsize\bfseries Table {number}. {TITLES[number]}.}}\\*[3pt]"
    lines += [title, *header, r"\endfirsthead", rf"\multicolumn{{15}}{{l}}{{Table {number} (continued)}}\\",
              *header, r"\endhead", r"\midrule\endfoot", r"\bottomrule\endlastfoot"]
    def style(v, n):
        return rf"\textbf{{{v}}}" if n == 0 else rf"\underline{{{v}}}" if n == 1 else v
    for name, panel in frame.groupby("panel", sort=False):
        lines.append(rf"\multicolumn{{15}}{{l}}{{\itshape {name}}}\\*")
        for row in display(panel, style):
            lines.append(" & ".join(row).replace("—", "--") + r"\\")
    lines += [r"\end{longtable}\endgroup",r"\noindent{\footnotesize "+
              "ROC denotes ROC-AUC. V-PR and V-ROC denote VUS-PR and VUS-ROC. " + note(frame, number) + r"\par}"]
    return "\n".join(lines)+"\n"


def build(output, pdf=False):
    output.mkdir(parents=True, exist_ok=True)
    for number, frame in paper_frames().items():
        stem = output / f"table{number}"
        frame.to_csv(stem.with_name(stem.name+"_long.csv"), index=False)
        keyed = frame.set_index(["panel", *META, "domain"], verify_integrity=True)
        measures = keyed[list(METRICS)].unstack("domain").swaplevel(axis=1)
        grouped = measures.reindex(columns=pd.MultiIndex.from_product([DOMAINS, METRICS]))
        grouped.reindex(keyed.index.droplevel("domain").unique()).to_csv(stem.with_suffix(".csv"))
        stem.with_suffix(".md").write_text(markdown(frame, number), encoding="utf-8")
        stem.with_suffix(".tex").write_text(latex(frame, number), encoding="utf-8")
    if pdf:
        document = (r"\documentclass[10pt]{article}\usepackage[a4paper,margin=0.68in]{geometry}"
                    r"\usepackage{booktabs,longtable}\begin{document}" + "\n")
        document += "\n\\clearpage\n".join(rf"\input{{table{i}.tex}}" for i in (1,2,3)) + "\n\\end{document}\n"
        (output/"main_tables.tex").write_text(document, encoding="utf-8")
        subprocess.run(["tectonic","main_tables.tex"], cwd=output, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    build(args.output, args.pdf)
