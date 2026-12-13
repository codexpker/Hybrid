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
from range_factorial import paper as factorial
from range_order_review import publication as order_comparison
from range_final_tables import write_tables, render, as_markdown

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
    note = ("**Table 3a. Balanced timing diagnostic.** Cells show the first sample and a redraw from the same process. "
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
    """Draw the two-view computation and the shared sender/receiver read."""
    from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
    fig, a = plt.subplots(figsize=(13, 8.25))
    a.set(xlim=(0,130),ylim=(0,82.5),aspect="equal")
    a.axis("off")
    navy, blue, orange, teal, gray = "#102d47","#315f9a","#c35523","#007567","#627993"
    def t(x,y,s,size=10,c=navy,align="left",bold=False):
        a.text(x,y,s,ha=align,va="center",fontsize=size,color=c,
               weight="bold" if bold else "normal")
    def arrow(x,y,u,v,color=gray):
        a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",color=color,
                                  mutation_scale=11,linewidth=1.5,shrinkA=0,shrinkB=0))
    def rect(x,y,w,h,c):
        a.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor="none"))
    def matrix(x,y,rows,cols,w,h,c):
        for j in range(rows):
            for i in range(cols):
                rect(x+i*w,y+j*h,.87*w,.88*h,c)
                a.patches[-1].set_alpha(.2+.7*np.cos(i+.5*j)**2)
    for top,base,bg,title in [(82,58,"#edf3fa","1    Complementary reconstruction"),
                     (57,27,"#edf7f4","2    Read within each masked view"),
                     (26,0,"#f9f2ea","3    Restore scale and score the endpoint")]:
        rect(0,base,130,top-base,bg)
        t(2,top-2.5,title,12,navy,bold=True)
    time=np.linspace(0,1,192)
    for i in range(3):
        y=73-i*4.6
        signal=np.sin(9*time-.6*i)+.38*np.cos(31*time-2*i)
        a.plot(2+23*time,y+signal,color=blue,lw=1.4)
        mask=np.roll([0,1,0,1,1,0,1,0,0,1,1,0],2*i)
        for p in range(12):
            for j in range(2):
                rect(31+1.8*p,y-1.6+1.8*j,1.6,1.45,
                     ("#bac7d5" if mask[p]==j else [teal,blue][j]))
    t(2,60.2,"192 samples × J channels")
    t(31,60.2,"Six hidden patches per view")
    arrow(25.8,68,30,68)
    arrow(53,68,58,68)
    for i in range(3):
        matrix(59+4*i,64.5+i,4,4,1.6,1.8,blue)
    t(58,60.2,"Shared Mixer × 3")
    arrow(75,68,81,68)
    matrix(82,64,3,8,2,3,blue)
    t(82,60.2,"Patch encoding "+r"$e_{c,p}$")
    arrow(99,68,104,68)
    t(106,72,"Receiver query",11,blue,bold=True)
    t(106,68,r"$q=Q(e_{c,p})+\beta_b$")
    t(106,63.8,r"$\alpha_p=\sigma(g(\bar e_p))$")
    arrow(116,61,116,57.4,blue)
    t(2,49.8,"Visible sender slices",11,teal,bold=True)
    for i,lag in enumerate([0,4,16,32]):
        y=45-4*i
        t(2,y,rf"$\ell={lag}$",9)
        x=np.arange(64)
        sig=.93*np.sin(.23*x)+.44*np.sin(.53*x)
        a.plot(9+x*.34,y+sig,color="#b9c9c9",lw=.9)
        sl=slice(48-lag,64-lag)
        a.plot(9+x[sl]*.34,y+sig[sl],color=teal,lw=2.4)
    t(2,29.4,"No wrap or samples after t",9)
    arrow(31,40,35,40,teal)
    t(36,49.8,"Shared rotation",11,teal,bold=True)
    a.add_patch(Circle((44,40),6,fill=False,color="#9bb7ba"))
    arrow(37,40,51,40)
    arrow(44,33,44,47)
    arrow(44,40,48.4,44,orange)
    t(49,45,r"$\alpha_p$",10,orange)
    t(35,29.4,r"DFRFT $\cdot$ 16 coefficients",9)
    arrow(52,40,56,40,teal)
    t(57,49.8,"Four bands",11,teal,bold=True)
    for i in range(4):
        for j in range(4):
            for k,color in enumerate([blue,orange]):
                v=np.sin((i*4+j+1)*1.73+.9*k)
                rect(57+i*5+j+.4*k,43-6*k,.39,2.3*v,color)
    t(57,32.7,"Real / imaginary",9)
    t(57,29.4,"+ visibility, lag, sender",9)
    arrow(77,40,82,40,teal)
    t(83,49.8,"Keys and values",11,teal,bold=True)
    matrix(83,36,4,6,1.4,2.5,teal)
    matrix(93,36,4,6,1.4,2.5,orange)
    t(83,31,r"$K(t)+\beta_b$    $V(t)$")
    arrow(102,40,106,40,teal)
    t(107,49.8,"Masked attention",11,teal,bold=True)
    for j in range(4):
        xx=107+np.arange(7)*2.9
        a.bar(xx,1.85*np.cos(.75*xx+j)**6,bottom=35+j*3,width=2,color=teal)
    t(107,31,"Band weighting → r",9)
    arrow(116,29,116,26,teal)
    t(106,20,"Residual direction",10,orange,bold=True)
    a.add_patch(Circle((110,10),5,fill=False,color="#beab92"))
    arrow(110,10,115,10,blue)
    arrow(115,10,122,17,teal)
    arrow(110,10,122,17,gray)
    arrow(110,10,114.32,12.52,orange)
    t(115,8,"e",10,blue)
    t(116,14.8,"h",10,orange)
    t(123,16,"e + r",9)
    t(106,2.5,"Reference radius ‖e‖",9)
    arrow(104,11.5,98,11.5,orange)
    t(73,20,"Shared reconstruction head",10,orange,bold=True)
    for j in range(2):
        mask=np.roll([0,1,0,1,1,0,1,0,0,1,1,0],2*j)
        for p in range(12):
            rect(73+p*2,10+j*3,1.8,2,[teal,blue][mask[p]])
    t(73,5,"Stitch hidden predictions",9)
    arrow(72,11.5,67,11.5,orange)
    t(37,20,"Training",10,orange,bold=True)
    t(37,15,"Masked MSE + patch contrast")
    t(37,10.5,"Source replay for adaptation")
    t(37,6,"Event ranking with labels")
    a.plot([33,33],[3,21],color="#cebcaa",lw=1)
    t(2,20,"Deployment",10,orange,bold=True)
    t(2,15,"Absolute error + cosine gap")
    t(2,10.5,"Mean over channels and")
    t(2,6,"five mask pairs at time t")
    vector_figure(fig, output, "range_c_architecture")



def factor_plot(output):
    from range_factorial import matched
    raw, per_run = matched()
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 2.4),
                             gridspec_kw={"width_ratios":[1, 1, 1.28], "wspace":.49})
    colors = ("#21608b", "#c35727", "#007663")
    for ax, key, title in zip(axes[:2], ["Joint gain","Interaction"],
                              ["(a) Full minus synchronous", "(b) Interaction"]):
        ax.set_title(title, fontsize=10, loc="left", weight="bold")
        for i, (domain,color) in enumerate(zip(["PSM","SWaT","SMD"],colors)):
            v = per_run[(per_run.estimate==key)&(per_run.domain==domain)].AP.values
            ax.plot([v.min(), v.max()],[i,i], color=color, linewidth=1.3)
            ax.scatter(v,i+np.array([-.12,0,.12]),s=29,ec=color,fc="white",zorder=3)
            ax.scatter(v.mean(),i,marker="D",s=26,c=color,zorder=4)
        ax.set_yticks([0,1,2],labels=["PSM","SWaT","SMD"])
        ax.set_xticks([-.005,0,.005,.01,.015])
        ax.set_xlim(-.008,.016)
        ax.set_ylim(2.5,-.5)
        ax.set_xlabel("Paired change in AP",fontsize=9)
        ax.axvline(0,color="#506070",lw=.8,ls="--",zorder=0)
    ax = axes[-1]
    g = raw[(raw.estimate=="Joint gain")&(raw.domain=="SMD")]
    v = g.groupby("task").AP.mean().sort_values()
    j = np.arange(1,len(v)+1)
    ax.axhline(0,color="#506070",lw=.8)
    ax.bar(j,v,color=np.where(v>0,colors[2],colors[1]),width=.85)
    ax.set_xlabel("Device rank by mean AP difference",fontsize=9)
    ax.set_xticks([1,7,14,21,28])
    ax.set_title("(c) Full minus synchronous on SMD",fontsize=10,loc="left",weight="bold")
    for a in axes:
        a.spines[["top","right","left"]].set_visible(False)
        a.tick_params(labelsize=8, length=2)
    vector_figure(fig,output,"range_c_factorial")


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
        ax.set_yticks(range(3), ("U − Z", "U − S", "Ours U − MMA U"))
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.25)
    fig.supxlabel("Query AP difference (mean ± SD over three paired seeds)")
    fig.tight_layout()
    vector_figure(fig, output, "range_c_adaptation")


def transfer_effects():
    n = pd.read_csv(WORK/"target_paired_summary.csv",float_precision="round_trip")
    u = load("table2_original_effects").replace({"domain":{"SWAT":"SWaT"}})
    u["panel"] = "QUERY"
    k = pd.concat([n,u]).set_index(["panel","contrast","domain"],verify_integrity=True)
    rows = []
    for panel, name, text in [
        ("PUBLIC","Ours N source init minus random init","N initialization, public"),
        ("QUERY","Ours N source init minus random init","N initialization, query"),
        ("QUERY","C-U minus C-S","Mixed data, U vs. S"),
        ("QUERY","Target data interaction: (C-U minus C-S) minus (A-U minus A-S)","Mixed data interaction"),
        ("QUERY","C-F minus C-normal_support","Event vs. normal support"),
        ("QUERY","C-F minus A-F","Event training vs. MMA"),
        ("QUERY","C-F minus C-scratch_F","Event initialization")]:
        row = {"AP contrast":text}
        for domain in ("PSM","SWaT","SMD"):
            z = k.loc[panel,name,domain]
            row[domain]=f"{z.AP:+.4f} ± {z.AP_sd:.4f}"
        rows.append(row)
    return ("**Table 2a. Paired effects on average precision.** "
            "Means and sample standard deviations across three repetitions. Initialization compares source and random weights. "
            "The interaction subtracts MMA's mixed-data effect from ours. Only the first row uses public intervals. "
            "The last three rows use the ten eligible SMD machines. Other rows use all 28.\n\n"+
            pd.DataFrame(rows).to_markdown(index=False,disable_numparse=True))


def repeated_targets():
    paired = pd.read_csv(WORK/"target_paired_summary.csv")
    scores = paired.set_index(["panel", "domain", "contrast"], verify_integrity=True)
    def changes(panel, contrast):
        return ", ".join(f"{scores.loc[(panel, domain, contrast), 'AP']:+.4f}"
                         for domain in ("PSM", "SWaT", "SMD"))

    init = changes("QUERY", "Ours N source init minus random init")
    reference = changes("QUERY", "MMA N source init minus random init")
    event = changes("QUERY", "C-F minus C-normal_support")
    frozen = changes("QUERY", "C-F minus C-Z")
    random = changes("QUERY", "C-F minus C-scratch_F")
    effects = pd.read_csv(WORK/"fewshot_concentration.csv")
    devices = effects[effects.metric.eq("AP")].set_index("contrast")
    support = devices.loc["C-F minus C-normal_support"]
    backbone = devices.loc["C-F minus A-F"]
    ap = pd.read_csv(WORK/"fewshot_pairs.csv",float_precision="round_trip")
    gains = ap[ap.task.str.startswith("machine") & ap.contrast.eq("C-F minus C-normal_support")].groupby("task").AP.mean()
    assert len(gains)==10 and (gains>0).sum()==support.wins
    two_share = gains.nlargest(2).sum()/gains[gains>0].sum()
    return (
        "**Does multi-source initialization help target-normal training?** "
        f"With subsequent training held fixed, source initialization changes query AP by {init} "
        f"on PSM, SWaT and SMD, respectively. Complete MMA shows the same signs ({reference}). "
        "On SMD both models benefit on all four measures. On SWaT the proposed model also loses "
        "0.0026 VUS-PR and 0.0270 VUS-ROC here, reversing the small gains on the public interval.\n\n"
        "**What does the labeled event add?** "
        f"Across PSM, SWaT and SMD, the event changes AP by {event} relative to normal-support "
        f"continuation and by {frozen} relative to Z. The corresponding differences are {random} "
        "for source versus random initialization. On PSM the labeled event "
        "helps the proposed model, yet its final AP (0.5342) remains below complete MMA F (0.5532). "
        "On SWaT the event lowers all four measures against normal support.\n\n"
        f"Given the same event support, the proposed detector outperforms MMA on {int(backbone.wins)} of ten SMD machines "
        f"(mean AP difference {backbone['mean']:+.4f}, median {backbone['median']:+.4f}). "
        f"Yet adding the event to normal support improves AP on only {int(support.wins)} machines. "
        f"AP falls on {int(support.losses)} and stays unchanged on one. "
        f"The median change is {support['median']:+.4f} and the largest gain accounts for "
        f"{support.largest_positive_share:.1%} of the summed gains. The two largest gains together account for "
        f"{two_share:.2%}. All repetitions share the same support "
        "event within a device."
    )


def new_results():
    from range_postread import comparisons, efficiency, OUT
    _, per = comparisons()
    results = []
    for arm, label in (("l2", "unit normalization"), ("layer_norm", "LayerNorm")):
        subset = per[per.arm.eq(arm)]
        changes = subset.groupby("domain").AP_diff.mean()
        deltas = ", ".join(f"{changes[d]:+.6f}" for d in ("PSM","SWaT","SMD"))
        wins = int((subset.AP_diff > 0).sum())
        results.append(f"Relative to {label}, restoring the encoder radius changes mean AP by {deltas} "
                       f"on PSM, SWaT and SMD, with {wins} of nine paired differences positive.")
    costs = efficiency()
    main = pd.concat([pd.read_csv(OUT/f"efficiency_{a}.csv").assign(arm=a) for a in ("A","C")])
    ps = main[main.channels.eq(25) & main.batch.eq(1)].set_index("arm")
    ratio = ps.loc["C","median_ms"]/ps.loc["A","median_ms"]
    work = ps.loc["C","dense_products_mac_per_window"]/ps.loc["A","dense_products_mac_per_window"]
    note = ("**Table 4. Inference at native context lengths.** "
            f"FP32 on one {main.gpu.iloc[0]}, with 20 warm-up and 100 synchronized timed calls. "
            "Median and P95 are milliseconds per batch, rate is input windows per second and MiB is peak "
            "allocated device memory. MMAC counts selected dense products in millions per window. "
            "Dashes indicate missing comparable arithmetic counts.")
    after = (f"At 25 channels and batch size one the full read costs {work:.2f} times the backbone's "
             f"counted arithmetic and {ratio:.2f} times its median latency. The detector and MMA each "
             "score one endpoint per window using five mask pairs. TimeRadar uses ten reconstructions "
             "for its variance statistic. LEFT returns a retrospective tile of scores and includes its host "
             "reduction. These timing units cannot be converted directly to a ranking of online alarm rates.")
    rank_rows = []
    for name, opt in (("Unit norm", "l2"), ("LayerNorm","layer_norm")):
        for d in ("PSM","SWaT","SMD"):
            block = per[(per.arm == opt) & (per.domain == d)]
            row = {"Comparator":name,"Dataset":d}
            row.update({DISPLAY[m]:f"{block[m+'_diff'].mean():+.6f} ± {block[m+'_diff'].std():.6f}" for m in METRICS})
            rank_rows.append(row)
    results.append("\n\n**Table D1. Full read minus each trained normalization control.** "
                   "Means and sample standard deviations use the three paired source runs.\n\n"+
                   pd.DataFrame(rank_rows).to_markdown(index=False,disable_numparse=True))
    return " ".join(results).replace(" \n", "\n"), note+"\n\n"+costs.to_markdown(index=False,disable_numparse=True)+"\n\n"+after




def document():
    order_results, order_spread, order_devices = order_comparison()
    postread, cost = new_results()
    paired, _ = factorial()
    text = DRAFT.read_text(encoding="utf-8")
    frames = paper_frames()
    _,blocks = render(frames)
    for name, body in (("public",as_markdown(blocks[0],1)), ("adaptation",as_markdown(blocks[1],2)),
                       ("structure",as_markdown(blocks[2],3)),
                       ("archive_support", markdown(frames["B1"], "B1")),
                       ("archive_left", markdown(frames["B2"], "B2")),
                       ("paired",paired), ("transfer_effects", transfer_effects()),
                       ("order_results",order_results), ("order_spread",order_spread),
                       ("order_devices",order_devices),
                       ("postread",postread),("efficiency",cost),("timing", balanced_timing()),("target_repeats", repeated_targets())):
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
    factor_plot(figures)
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
        write_tables(output/"tables",frames)
        for number, name in ((1, "public"), (2, "adaptation"), (3, "structure"),
                             ("B1", "archive_support"), ("B2", "archive_left")):
            end = ""
            pattern = rf"(<!-- BEGIN GENERATED {name} -->).*?(?={end}<!-- END GENERATED {name} -->)"
            fence = chr(96)*3
            code = (rf"\input{{tables/table{number}.tex}}" if isinstance(number,int) else latex(frames[number],number))
            block = "\n\n" + fence + "{=latex}\n" + code + "\n" + fence + "\n\n"
            printable, count = re.subn(pattern, lambda m: m[1]+block, printable, flags=re.DOTALL)
            assert count == 1, name
        # Wide supplemental tables need fixed numeric columns, not wrapped cell text.
        for name, size in (("transfer_effects","9.3"), ("paired","8.4"), ("postread", "7.7"),
                           ("order_results","8.6"), ("order_spread","8.4"), ("order_devices","9.0"), ("efficiency", "8.3"), ("timing", "8.2")):
            section = printable.split("<!-- BEGIN GENERATED "+name+" -->",1)[1].split("<!-- END GENERATED "+name+" -->",1)[0]
            line_table = re.search(r"(?m)(?:^\|.*\n)+",section)[0]
            entries = [[v.strip() for v in line.strip("|").split("|")] for line in line_table.splitlines()]
            tex = [r"\begingroup\centering\fontsize{"+size+r"}{10}\selectfont",
                   r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.09}",
                   r"\begin{tabular}{@{}l"+"r"*(len(entries[0])-1)+r"@{}}\toprule",
                   " & ".join(entries[0])+r"\\\midrule"]
            for line in entries[2:]:
                tex.append(" & ".join(line)+r"\\")
            tex.extend([r"\bottomrule\end{tabular}\par\endgroup"])
            fence = chr(96)*3
            printable = printable.replace(line_table,fence+"{=latex}\n"+"\n".join(tex)+"\n"+fence+"\n")
        for label, height in [("Table 3a.",210), ("Table D1.",150), ("Table 4.",255), ("Table 2a.",155)]:
            printable = printable.replace("**"+label, "\\needspace{"+str(height)+"pt}\n\n**"+label)
        header = r"""\usepackage{booktabs,longtable,graphicx,needspace,caption}
\captionsetup[table]{hypcap=false,font=small,labelfont=bf,labelsep=period,singlelinecheck=false,justification=raggedright,skip=5pt}
\input{tables/format.tex}
\usepackage{microtype}
\setlength{\emergencystretch}{2em}
\setlength{\parskip}{4pt plus 1pt minus 1pt}
\setlength{\parindent}{0pt}
\raggedbottom
\renewcommand{\topfraction}{.85}
\renewcommand{\bottomfraction}{.75}
\renewcommand{\textfraction}{.10}
\clubpenalty=10000
\widowpenalty=10000
"""
        (output/"tables.sty.tex").write_text(header,encoding="utf-8")
        (output/"draft.print.md").write_text(printable,encoding="utf-8")
        bib = (DRAFT.parent/"references.bib").read_text(encoding="utf-8")
        entries = re.split(r"(?m)(?=^@\w+\{)",bib)
        entries = [item for item in entries if item.startswith("@") and
                   re.search("@"+re.escape(item.split("{",1)[1].split(",",1)[0])+r"\b",printable)]
        (output/"references.bib").write_text("\n".join(entry.strip() for entry in entries)+"\n",encoding="utf-8")
        subprocess.run(["pandoc","draft.print.md","--to=latex","--standalone","--citeproc",
                        "-H","tables.sty.tex","--bibliography","references.bib","-V","geometry:a4paper,left=18mm,right=18mm,top=18mm,bottom=20mm",
                        "-V","fontsize=10pt","--wrap=none","-o","main.tex"],cwd=output,check=True)
        source = (output/"main.tex").read_text(encoding="utf-8")
        title = text.splitlines()[0].removeprefix("# ")
        source = source.replace(r"\begin{document}",r"\hypersetup{pdftitle={"+title+"}}\n"+r"\begin{document}")
        source = source.replace(r"\begin{figure}",r"\begin{figure}[htbp]")
        source = re.sub(r"\\section\{(Masked Cross-Channel .*?)\}\\label\{[^}]+\}",
                        lambda m: r"\begin{center}\Large\bfseries "+m[1].replace(" Fractional Fourier",r"\\Fractional Fourier")+r"\end{center}",source)
        source = source.replace(r"\subsection{Abstract}\label{abstract}",
                                r"\noindent\textbf{Abstract.}\enspace\ignorespaces").replace(
                                "\\ignorespaces\n\n",r"\ignorespaces ")
        # Number display equations in document order. Keep the main typeset parts independently editable.
        source = re.sub(r"(?<!\\)\\\[\n(.*?)\n\\\]",lambda m:r"\begin{equation}"+"\n"+m[1]+"\n"+r"\end{equation}",source,flags=re.S)
        source = re.sub(r"\\includegraphics\[keepaspectratio,alt=\{SWaT event",
                        lambda m: m[0].replace("keepaspectratio",r"width=.66\linewidth,keepaspectratio"),source)
        # Keep bibliographic entries together at page boundaries.
        source = source.replace(r"\bibitem[\citeproctext]",r"\needspace{49pt}\bibitem[\citeproctext]")
        opening = source.index(r"\noindent\textbf{Abstract.}")
        stop = source.index(r"\subsection{2. Related Work}",opening)
        (output/"Abstract-and-contributions.tex").write_text(source[opening:stop].rstrip()+"\n",encoding="utf8")
        source=source[:opening]+r"\input{Abstract-and-contributions.tex}"+"\n\n"+source[stop:]
        (output/"main.tex").write_text(source,encoding="utf-8")
        subprocess.run(["tectonic","--keep-logs","main.tex"],cwd=output,check=True)
        shutil.copy2(output/"main.pdf",output/"range_c_review.pdf")


if __name__ == "__main__":
    main()
