"""Build the current C review from the sealed experiment CSVs."""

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
MODELS = {"Complete range-restored reading": "Range-restored detector (C)",
          "Complete MMA, matched eval training": "Complete MMA (A)",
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
                                         "Range-restored detector (C)": "Normal source"})
        else:
            x["Permission"] = title.split(",")[0]
        x = x.rename(columns={"domain": "Data", "model": "Method", "entities": "Units"})
        rendered.append(f"**{title}**\n\n" + columns(x, ("Data", "Method", "Units", "Permission")))
    return "\n\n".join(rendered)


def adaptation():
    zsu = load("table2_original").replace({"domain": {"SWAT": "SWaT"}})
    zsu = zsu.sort_values(["domain", "arm", "mode"]).rename(columns={
        "domain": "Data", "arm": "Model", "mode": "Setting", "devices": "Units"})
    f = load("table2_query_seed2025")
    f = f[f.arm.eq("C") & ~f.cohort.eq("SMD28") & f["mode"].isin(
        ("N", "Z", "F", "normal_support", "scratch_F"))].copy()
    f["cohort"] = f.cohort.replace({"SMD10": "SMD"})
    f["mode"] = f["mode"].replace({"normal_support": "Normal support", "scratch_F": "Random-init F"})
    f = f.rename(columns={"cohort": "Data", "mode": "Setting", "devices": "Units"})
    return ("**Same-QUERY Z/S/U, three paired seeds**\n\n" + columns(zsu, ("Data", "Model", "Setting", "Units")) +
            "\n\n**C on the few-shot cohort and its known-normal diagnostic, seed 2025**\n\n" +
            columns(f, ("Data", "Setting", "Units")))


def structure():
    x = load("table3_structure_original")
    x["contrast"] = x.contrast.replace({
        "C minus A": "C − MMA", "C minus B": "C − add", "C minus D": "C − time",
        "C minus E": "C − Fourier", "C minus F": "C − self", "C minus G": "C − lag 0",
        "C minus group mean": "C − group mean"})
    x = x.rename(columns={"domain": "Data", "contrast": "Source-matched contrast"})
    m = load("table3_mechanisms").query("arm in ['C','group_mean'] and unit=='system'").copy()
    m["comparison"] = (m.scenario + " " + m.comparison).map({
        "platform propagated-clean": "Legitimate platform vs. clean",
        "platform violation-propagated": "Violation vs. legitimate platform",
        "short_response delay-propagated": "Extra delay vs. legitimate propagation",
        "short_response propagated-clean": "Legitimate propagation vs. clean",
        "short_response weak-clean": "Eight-point weak change vs. clean"})
    assert m.comparison.notna().all()
    m = m.replace({"arm": {"group_mean": "Group mean"}}).rename(
        columns={"comparison": "System comparison", "arm": "Method"})
    return (columns(x, ("Data", "Source-matched contrast")) + "\n\n**Fixed mechanism records**\n\n" +
            columns(m, ("System comparison", "Method"), ("AUC",)))


def architecture(output):
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    ax.set(xlim=(0, 10.5), ylim=(0, 3.1))
    ax.axis("off")
    def box(x, y, label, color):
        ax.text(x, y, label, ha="center", va="center", fontsize=9, color="#142636",
                bbox={"boxstyle": "round,pad=.45", "facecolor": color, "edgecolor": "#82a0ad"})
    def arrow(a, b):
        ax.annotate("", b, a, arrowprops={"arrowstyle": "->", "color": "#315568", "lw": 1.1})
    box(1.1, 1.6, "192 arrived samples\nComplementary views", "#f2f5f8")
    box(3.9, 2.45, "MMA shared encoder\nReceiver encoding e", "#dcecf2")
    box(4.05, .68, "Original-axis lag slices\nCommon fractional coordinates", "#e4f0e8")
    box(6.8, 1.6, "Visible peer read r\nRange restoration", "#dcecf2")
    box(9.45, 1.6, "Shared head\nEndpoint score", "#f2f5f8")
    for a, b in [((2.08, 1.76), (3.04, 2.28)), ((2.08, 1.39), (2.95, .86)),
                 ((4.85, 2.32), (5.9, 1.77)), ((5.25, .79), (5.9, 1.45)),
                 ((7.68, 1.6), (8.63, 1.6))]:
        arrow(a, b)
    ax.text(6.8, 2.64, "Shared order from visible encodings", ha="center", fontsize=8, color="#315568")
    fig.savefig(output / "range_c_architecture.png", dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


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
    fig.savefig(output / "range_c_adaptation.png", dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def document():
    text = DRAFT.read_text(encoding="utf-8")
    for name, body in (("public", public()), ("adaptation", adaptation()), ("structure", structure())):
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
    effect_plot(figures)
    if args.refresh_source:
        DRAFT.write_text(text, encoding="utf-8")
        for png in figures.glob("range_c_*.png"):
            (DRAFT.parent / "figures" / png.name).write_bytes(png.read_bytes())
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
        subprocess.run(["pandoc", "draft.md", "--pdf-engine=tectonic", "-V", "geometry:margin=0.68in",
                        "-V", "fontsize=10pt", "-o", "range_c_review.pdf"], cwd=output, check=True)


if __name__ == "__main__":
    main()
