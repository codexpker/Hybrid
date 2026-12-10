"""Build the method paper, figures and PDF from the sealed experiment tables."""

import argparse
from pathlib import Path
import re
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "manuscript/next_generation_20261115/draft.md"
TABLES = ROOT / "docs/experiments/lag_masked/range_restoration/u_repeats/tables"
METRICS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC"]
DISPLAY = dict(zip(METRICS, ("AP", "ROC-AUC", "VUS-PR", "VUS-ROC"), strict=True))
TIMING = TABLES.parents[1] / "propagation_timing" / "sealed"
MODELS = {"Complete range-restored reading": "Proposed",
          "Complete MMA, matched eval training": "Complete MMA",
          "TimeRadar (official pretrained)": "TimeRadar"}


def load(name):
    return pd.read_csv(TABLES / f"{name}.csv", float_precision="round_trip")


def columns(data, metadata, metrics=METRICS):
    result = data[list(metadata)].copy()
    for metric in metrics:
        values = [f"{value:.4f}" for value in data[metric]]
        if f"{metric}_sd" in data:
            values = [value if pd.isna(sd) else f"{value} ± {sd:.4f}"
                      for value, sd in zip(values, data[f"{metric}_sd"], strict=True)]
        result[DISPLAY.get(metric, metric)] = values
    return result.to_markdown(index=False, disable_numparse=True)


def public():
    frame = load("table1_original").replace({"domain": {"SWAT": "SWaT"}})
    source = frame[frame.model.isin(list(MODELS)[:2])]
    pretrained = frame[frame.model.isin(("TimeRadar (official pretrained)", "TimeRCD", "DADA"))]
    normal = frame[frame.model.isin(("PCA", "LEFT"))]
    overlap = load("table1_CATCH_common").replace({"domain": {"SWAT": "SWaT"}})
    overlap = overlap[overlap.model.isin(("Complete range-restored reading", "CATCH"))]
    panels = (
        ("Normal source training, original public axis", source),
        ("Frozen external pretraining, original public axis", pretrained),
        ("Target-normal training, original public axis", normal),
        ("CATCH coverage intersection, separate public axis", overlap),
    )
    rendered = []
    for title, part in panels:
        x = part.assign(model=part.model.replace(MODELS)).sort_values(["domain", "model"])
        if title.startswith("CATCH"):
            x["Permission"] = x.model.map({"CATCH": "Target normal",
                                         "Proposed": "Normal source"})
        metadata = ("Data", "Method", "Units")
        if title.startswith("CATCH"):
            metadata += ("Permission",)
        x = x.rename(columns={"domain": "Data", "model": "Method", "entities": "Units"})
        rendered.append(f"**{title}**\n\n" + columns(x, metadata))
    return ("<!-- TABLE PAGE -->\n\n**Table 1a. Public detection by training permission.**\n\n"
            + "\n\n".join(rendered[:3])
            + "\n\n<!-- TABLE PAGE -->\n\n**Table 1b. CATCH common-axis comparison.**\n\n"
            + rendered[3])


def adaptation():
    zsu = load("table2_original").replace({"domain": {"SWAT": "SWaT"}})
    zsu = zsu.sort_values(["domain", "arm", "mode"]).rename(columns={
        "domain": "Data", "arm": "Model", "mode": "Setting", "devices": "Units"})
    zsu["Model"] = zsu.Model.replace({"A":"MMA","C":"Proposed"})
    f = load("table2_query_seed2025")
    f = f[f.arm.eq("C") & ~f.cohort.eq("SMD28") & f["mode"].isin(
        ("N", "Z", "S", "U", "F", "normal_support", "scratch_F"))].copy()
    f["cohort"] = f.cohort.replace({"SMD10": "SMD"})
    f["mode"] = f["mode"].replace({"normal_support": "Normal support", "scratch_F": "Random-init F"})
    f = f.rename(columns={"cohort": "Data", "mode": "Setting", "devices": "Units"})
    return ("<!-- TABLE PAGE -->\n\n**Table 2. Same-QUERY Z/S/U, three paired seeds.**\n\n" + columns(zsu, ("Data", "Model", "Setting", "Units")) +
            "\n\n**Few-shot cohort and known-normal diagnostic, seed 2025.**\n\n" +
            columns(f, ("Data", "Setting", "Units")))


def structure():
    x = load("table3_structure_original").replace({"domain": {"SWAT": "SWaT"}})
    x["contrast"] = x.contrast.replace({
        "C minus A": "C − MMA", "C minus B": "C − add", "C minus D": "C − time",
        "C minus E": "C − Fourier", "C minus F": "C − self", "C minus G": "C − lag 0",
        "C minus group mean": "C − group mean"})
    x = x.rename(columns={"domain": "Data", "contrast": "Source-matched contrast"})
    m = load("table3_mechanisms").query("arm in ['A','C','group_mean'] and unit=='system'").copy()
    m["comparison"] = (m.scenario + " " + m.comparison).map({
        "platform propagated-clean": "Legitimate platform vs. clean",
        "platform violation-propagated": "Violation vs. legitimate platform",
        "short_response delay-propagated": "Extra delay vs. legitimate propagation",
        "short_response propagated-clean": "Legitimate propagation vs. clean",
        "short_response weak-clean": "Eight-point weak change vs. clean"})
    assert m.comparison.notna().all()
    m = m.replace({"arm": {"A": "MMA", "C": "Proposed", "group_mean": "Group mean"}}).rename(
        columns={"comparison": "System comparison", "arm": "Method"})
    return ("<!-- TABLE PAGE -->\n\n**Table 3. Source-matched structural controls and system mechanism checks.**\n\n" +
            columns(x, ("Data", "Source-matched contrast")) + "\n\n**Original fixed mechanism records**\n\n" +
            columns(m, ("System comparison", "Method"), ("AUC",)))


def balanced_timing():
    x = pd.read_csv(TIMING / "summary.csv")
    names = dict(A="MMA", B="Additive read", C="Proposed", D="Fixed time", E="Fixed Fourier",
                 F="Self only", G="Zero lag", group_mean="Group mean", amplitude="Endpoint magnitude",
                 normal_reference="Normal conditional residual")
    metrics = ["system_EL_EE","system_LE_LL","system_balanced","local_balanced","D_norm_mean"]
    scores = x.groupby(["bank", "arm"])[metrics].mean()
    rows = []
    for key, label in names.items():
        a,b = [scores.loc[(bank,key)] for bank in ("sealed_warmup_discarded","same_process_repeat")]
        rows.append(dict(Method=label, **{
            column: (f"{a[field]:.2e} / {b[field]:.2e}" if field == "D_norm_mean"
                     else f"{a[field]:.4f} / {b[field]:.4f}")
            for column,field in zip(("EL vs. EE","LE vs. LL","Balanced system","Balanced local",
                  "Scaled D"),metrics,strict=True)}))
    note = ("**Table 4. Balanced timing diagnostic.** Cells show original bank / same-process repeat. "
            "Learned rows average three frozen source seeds over six conditions. "
            "Local AUC uses known receiver identity. Scaled D is the mean interaction divided within condition by independent clean SD.")
    return note + "\n\n" + pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True)


def vector_figure(fig, output, name):
    matplotlib.rcParams["svg.hashsalt"] = "range-c-paper"
    for extension in ("svg", "pdf"):
        meta = {"Date": None} if extension == "svg" else {"CreationDate": None}
        path = output / f"{name}.{extension}"
        fig.savefig(path, bbox_inches="tight", facecolor="white", metadata=meta)
        if extension == "svg":
            svg = path.read_text(encoding="utf-8")
            path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                            encoding="utf-8")
    plt.close(fig)


def architecture(output):
    fig, ax = plt.subplots(figsize=(11.2, 5.3))
    ax.set(xlim=(0, 11.2), ylim=(0, 5.3))
    ax.axis("off")
    def box(x, y, label, color):
        ax.text(x, y, label, ha="center", va="center", fontsize=9, color="#142636",
                bbox={"boxstyle": "round,pad=.45", "facecolor": color, "edgecolor": "#82a0ad"})
    def arrow(a, b):
        ax.annotate("", b, a, arrowprops={"arrowstyle": "->", "color": "#315568", "lw": 1.1})
    box(1.05, 3.62, "Arrived window\n192 samples × channels", "#f2f5f8")
    box(3.00, 3.62, "Complementary masks\n6 / 12 patches per channel", "#f2f5f8")
    box(5.35, 4.55, "Shared MMA encoder\nVisible-view embeddings", "#dcecf2")
    box(5.35, 2.70, "Visible lag slices\nOriginal time axis", "#e4f0e8")
    box(7.35, 2.70, "Common patch order\nDiscrete FrFT bands", "#e4f0e8")
    box(7.78, 4.55, "Receiver query and masked\nsender × lag attention", "#dcecf2")
    box(10.12, 4.55, "Range restoration\nShared reconstruction head", "#dcecf2")
    box(9.73, 2.70, "Merge masked predictions\nOne estimate per position", "#f2f5f8")
    box(4.1, .82, "Absolute endpoint residual\nOriginal and predicted patch cosine", "#f2f5f8")
    box(8.75, .82, "Mean over channels\nand five mask pairs", "#f2f5f8")
    for a, b in [((1.98,3.62),(2.09,3.62)), ((4.0,3.79),(4.64,4.40)), ((4.0,3.45),(4.67,2.87)),
                 ((6.2,2.70),(6.47,2.70)), ((6.24,4.55),(6.85,4.55)), ((5.8,4.33),(7.04,2.93)),
                 ((7.77,2.93),(7.78,4.32)), ((8.76,4.55),(9.1,4.55)),
                 ((10.12,4.32),(9.81,2.94)), ((8.82,2.53),(4.87,1.05)), ((1.05,3.40),(3.34,1.05)),
                 ((5.4,.82),(7.72,.82))]:
        arrow(a, b)
    vector_figure(fig, output, "range_c_architecture")


def motivation(output):
    file = TABLES.parents[1] / "sealed" / "frozen_interface.csv"
    frame = pd.read_csv(file)
    labels = ["Source Z", "Reconstruction-only N", "Reconstruction-only U"]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    keys = ["raw_Z", "rec_only_N", "rec_only_U"]
    for column, style, label in (("e_norm","--","Encoder"),
                                  ("v_norm","-","After addition"),
                                  ("h_norm",":","After range restoration")):
        arm = "restored" if column=="h_norm" else "additive"
        source = frame[frame.head_interface.eq(arm)].set_index("endpoint").loc[keys]
        color = {"e_norm":"#54636a","v_norm":"#ac4d34","h_norm":"#17677b"}[column]
        ax.plot(range(3),source[column],style,marker="o",color=color,label=label)
    ax.set_xticks(range(3),labels)
    ax.set_ylabel("Mean representation norm")
    ax.set_ylim(.85,2.45)
    ax.grid(axis="y",alpha=.23)
    ax.legend(ncol=3,loc="upper left",frameon=False)
    fig.tight_layout()
    vector_figure(fig,output,"range_c_motivation")


def effect_plot(output):
    data = load("table2_original_effects").replace({"domain": {"SWAT": "SWaT"}})
    names = ["C-U minus C-Z", "C-U minus C-S", "C-U minus A-U"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3), sharex=True)
    for ax, dataset in zip(axes, ("PSM", "SWaT", "SMD"), strict=True):
        sub = data[data.domain.eq(dataset)].set_index("contrast").loc[names]
        ax.axvline(0, color="#788b93", lw=1)
        ax.errorbar(sub.AP, range(3), xerr=sub.AP_sd, fmt="o", color="#17677b", capsize=3)
        ax.set_title(dataset)
        ax.set_yticks(range(3), ("U − Z", "U − S", "C-U − A-U"))
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.25)
    fig.supxlabel("QUERY AP difference (mean ± SD over three paired seeds)")
    fig.tight_layout()
    vector_figure(fig, output, "range_c_adaptation")


def document():
    text = DRAFT.read_text(encoding="utf-8")
    for name, body in (("public", public()), ("adaptation", adaptation()), ("structure", structure()),
                       ("timing", balanced_timing())):
        pattern = rf"(<!-- BEGIN GENERATED {name} -->)\n.*?(<!-- END GENERATED {name} -->)"
        text, count = re.subn(pattern, lambda m: f"{m[1]}\n\n{body}\n\n{m[2]}", text, flags=re.DOTALL)
        if count != 1:
            raise ValueError(f"Expected exactly one generated block for {name}")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--refresh-source", action="store_true")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    text = document()
    architecture(figures)
    motivation(figures)
    effect_plot(figures)
    if args.refresh_source:
        DRAFT.write_text(text, encoding="utf-8")
        for graphic in figures.glob("range_c_*.svg"):
            (DRAFT.parent / "figures" / graphic.name).write_bytes(graphic.read_bytes())
    def portable(match):
        label, href = match.groups()
        if href.startswith(("http:", "https:", "#", "figures/")):
            return match[0]
        target = (DRAFT.parent / href).resolve()
        if not target.exists():
            raise FileNotFoundError(target)
        return f"[{label}](https://github.com/codexpker/Hybrid/blob/codex/latest/{target.relative_to(ROOT).as_posix()})"
    built = re.sub(r"\[([^\]\n]+)\]\(([^\n)]+)\)", portable, text)
    path = output / "draft.md"
    path.write_text(built, encoding="utf-8")
    if args.pdf:
        printable = built.replace("<!-- TABLE PAGE -->", "\\clearpage")
        printable = re.sub(r"(figures/range_c_[a-z]+)\.svg",r"\1.pdf",printable)
        (output/"draft.print.md").write_text(printable,encoding="utf-8")
        subprocess.run(["pandoc", "draft.print.md", "--pdf-engine=tectonic", "--citeproc",
                        "--bibliography",str(DRAFT.parent/"references.bib"),"-V","geometry:margin=0.68in",
                        "-V","fontsize=10pt","-o","range_c_review.pdf"],cwd=output,check=True)


if __name__ == "__main__":
    main()
