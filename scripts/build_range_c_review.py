"""Build the method paper, figures and PDF from the sealed experiment tables."""

import argparse
from pathlib import Path
import re
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import shutil
from range_c_main_tables import paper_frames, markdown, latex
from range_c_paper_supplement import WORK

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


def structure(frame):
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
    return (markdown(frame, 3) + "\n\n**Original fixed mechanism records**\n\n" +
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
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.7), layout="constrained")
    ax, lag, bands, kv, restore, score = axes.flat
    blue, teal, orange = "#356a85", "#1e847c", "#c85d37"
    t = np.arange(192)
    x = np.array([.6*np.sin((t-6*c)/11)+.23*np.cos(t/4+c) for c in range(3)])
    for c,row in enumerate(x):
        hide=np.roll(np.repeat([0,1,1,0,0,1,0,1,1,0,1,0],16),16*c).astype(bool)
        ax.plot(t,2*c+row,color="#c4cdd2",lw=1)
        ax.plot(t,np.where(hide,np.nan,2*c+row),color=blue,lw=1.6)
    ax.set(title="1   Complementary patch views",xlim=(0,192),yticks=[0,2,4],
           yticklabels=["c1","c2","c3"],xlabel="Sample in W192 (gray = hidden in this view)")
    for i, offset in enumerate([0,4,16,32]):
        ix=144-offset+np.arange(16)
        lag.plot(t,1.5*i+x[1]*.55,color="#c4cdd2",lw=.8)
        lag.plot(ix,1.5*i+x[1,ix]*.55,color=teal,lw=3)
    lag.set(title="2   Align sender on sample axis",xlim=(100,163),yticks=np.arange(4)*1.5,
            yticklabels=["lag 0","lag 4","lag 16","lag 32"],xlabel="Visible samples from each 16-point slice")
    ix=np.arange(16)
    bands.bar(ix-.18,np.cos(ix/3),width=.36,color=blue,label="Real")
    bands.bar(ix+.18,np.sin(ix/3),width=.36,color=orange,label="Imaginary")
    for k in [3.5,7.5,11.5]: bands.axvline(k,color="#999",ls=":",lw=.7)
    bands.legend(fontsize=7,loc="lower left",ncol=2)
    bands.set(title="3   Shared fractional coordinate",xlabel="Four bands at the patch's learned order",
              yticks=[],xticks=[1.5,5.5,9.5,13.5],xticklabels=["1","2","3","4"])
    att=np.array([[.07,.1,.26,.4,np.nan,.09,.04],[.24,.08,np.nan,.14,.16,.22,.11],
                  [np.nan,.25,.15,.15,.1,.1,.2]])
    kv.imshow(att/np.nansum(att),aspect="auto",cmap="Blues",interpolation="nearest")
    kv.set(title="4   Receiver Q × sender K",xlabel="Lag • blank = unavailable",ylabel="Weights on V",
           xticks=np.arange(7),xticklabels=["0","1","2","4","8","16","32"],yticks=[0,1,2],
           yticklabels=["sender 1","sender 2","sender 3"])
    angle=np.linspace(0,2*np.pi,200)
    restore.plot(np.cos(angle),np.sin(angle),":",lw=1,color="#89959b")
    for vec,label,col in [((.8,.6),"e",blue),((1.55,.5),"e+r",orange),((.952,.307),"h",teal)]:
        restore.annotate("",vec,(0,0),arrowprops=dict(arrowstyle="-|>",color=col,lw=2))
        restore.text(vec[0]+.03,vec[1]+.04,label,color=col)
    restore.set(title="5   Restore encoder scale",aspect="equal",xlim=(-1.12,1.95),ylim=(-1.12,1.12),
                xlabel="Head reads h along the updated direction",xticks=[],yticks=[])
    ix=np.arange(144,192)
    score.plot(ix,x[0,ix],label="Observed",color=blue)
    prediction=x[0,ix]-.12*np.cos(ix/6)-.6*np.exp(-((ix-190)/4)**2)
    score.plot(ix,prediction,"--",label="Stitched prediction",color=teal)
    score.vlines(191,x[0,-1],prediction[-1],color=orange,lw=3)
    score.set(title="6   Window-end detection",xlabel="|residual| + patch cosine deviation",yticks=[])
    score.legend(fontsize=7,loc="upper left")
    for a in axes.flat:
        a.title.set_fontsize(11)
        a.spines[["top","right"]].set_visible(False)
        a.tick_params(labelsize=8)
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


def repeated_targets():
    paired = pd.read_csv(WORK/"target_paired_summary.csv")
    scores = paired.set_index(["panel", "domain", "contrast"], verify_integrity=True)
    def changes(panel, contrast):
        return ", ".join(f"{scores.loc[(panel, domain, contrast), 'AP']:+.4f}"
                         for domain in ("PSM", "SWaT", "SMD"))

    init = changes("PUBLIC", "Ours N source init minus random init")
    reference = changes("PUBLIC", "MMA N source init minus random init")
    event = changes("QUERY", "C-F minus C-normal_support")
    frozen = changes("QUERY", "C-F minus C-Z")
    random = changes("QUERY", "C-F minus C-scratch_F")
    effects = pd.read_csv(WORK/"fewshot_concentration.csv")
    devices = effects[effects.metric.eq("AP")].set_index("contrast")
    support = devices.loc["C-F minus C-normal_support"]
    backbone = devices.loc["C-F minus A-F"]
    return (
        "**Does multi-source initialization help target-normal training?** "
        f"With the subsequent normal training held fixed, source initialization changes public AP by {init} "
        f"on PSM, SWaT and SMD, respectively. Complete MMA shows the same signs ({reference}). "
        "On SMD both models benefit on all four measures. On SWaT the proposed model loses point AP "
        "and ROC-AUC while gaining slightly on both range measures.\n\n"
        "**What does the labeled event add?** "
        f"On the same three datasets, the proposed model's AP changes by {event} against normal-support "
        f"continuation and by {frozen} against its frozen model. Source-initialized F changes AP by {random} "
        "against random-initialized F under identical support and replay permissions. On PSM the labeled event "
        "helps the proposed model, yet its final AP (0.5342) remains below complete MMA F (0.5532). "
        "On SWaT the event lowers all four measures against normal support.\n\n"
        f"On the ten eligible SMD devices, the proposed F exceeds MMA F in {int(backbone.wins)} cases "
        f"(mean AP difference {backbone['mean']:+.4f}, median {backbone['median']:+.4f}). "
        f"The effect of adding event supervision within the proposed model is more concentrated: "
        f"{int(support.wins)} devices gain, {int(support.losses)} lose and {int(support.ties)} is unchanged. "
        f"The median change is {support['median']:+.4f} and the largest positive device contributes "
        f"{support.largest_positive_share:.1%} of the summed gains. All repetitions share the same support "
        "event within a device. [Four-metric paired estimates](../../docs/experiments/lag_masked/range_restoration/paper_completion/STATUS.md)"
    )


def document():
    text = DRAFT.read_text(encoding="utf-8")
    frames = paper_frames()
    for name, body in (("public", markdown(frames[1], 1)), ("adaptation", markdown(frames[2], 2)),
                       ("structure", structure(frames[3])),
                       ("archive_support", markdown(frames["B1"], "B1")),
                       ("archive_left", markdown(frames["B2"], "B2")),
                       ("timing", balanced_timing()),("target_repeats", repeated_targets())):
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
        if target.suffix == ".png":
            shutil.copy2(target, figures/target.name)
            return f"[{label}](figures/{target.name})"
        return f"[{label}](https://github.com/codexpker/Hybrid/blob/codex/latest/{target.relative_to(ROOT).as_posix()})"
    built = re.sub(r"\[([^\]\n]+)\]\(([^\n)]+)\)", portable, text)
    path = output / "draft.md"
    path.write_text(built, encoding="utf-8")
    if args.pdf:
        printable = built.replace("<!-- TABLE PAGE -->", "\\clearpage")
        printable = re.sub(r"(figures/range_c_[a-z]+)\.svg",r"\1.pdf",printable)
        frames = paper_frames()
        for number, name in ((1, "public"), (2, "adaptation"), (3, "structure"),
                             ("B1", "archive_support"), ("B2", "archive_left")):
            end = r"\*\*Original fixed mechanism records\*\*|" if number == 3 else ""
            pattern = rf"(<!-- BEGIN GENERATED {name} -->).*?(?={end}<!-- END GENERATED {name} -->)"
            fence = chr(96)*3
            block = "\n\n" + fence + "{=latex}\n" + latex(frames[number], number) + "\n" + fence + "\n\n"
            printable, count = re.subn(pattern, lambda m: m[1]+block, printable, flags=re.DOTALL)
            assert count == 1, name
        (output/"tables.sty.tex").write_text(r"\usepackage{booktabs,longtable,graphicx}",encoding="utf-8")
        (output/"draft.print.md").write_text(printable,encoding="utf-8")
        subprocess.run(["pandoc", "draft.print.md", "--pdf-engine=tectonic", "--citeproc",
                        "-H","tables.sty.tex","--bibliography",str(DRAFT.parent/"references.bib"),"-V","geometry:a4paper,margin=0.68in",
                        "-V","fontsize=10pt","-o","range_c_review.pdf"],cwd=output,check=True)
if __name__ == "__main__":
    main()
