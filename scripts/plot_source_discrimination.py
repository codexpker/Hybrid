"""Show absolute performance and every SMD retention difference for the fixed seed."""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parents[1] / "docs/experiments/source_discrimination"


def readability_figures():
    out=D/"cross_background/readability"
    t=pd.read_csv(out/"comparison.csv")
    decomp=pd.read_csv(out/"decomposition.csv")
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout="constrained")
    colors={"fit":"#2a7899","select":"#bd6936"}
    for ax,source in zip(axes[:2],("TEP","HAI")):
        q=t[t.source==source]
        for j,role in enumerate(("fit","select")):
            v=q[q.role==role].set_index("readout")
            ax.bar(np.arange(3)+(j-.5)*.3,[v.loc[k,"AUC"] for k in ("A","B","C")],.3,label=role.upper(),color=colors[role])
        v=q[q.role=="select"].set_index("readout")
        ax.axhline(v.loc["R_original_system","AUC"],ls="--",color="gray",lw=1,label="Original R system SELECT")
        ax.axhline(.5,ls=":",color="black",lw=.8)
        ax.set(title=source,xticks=range(3),xticklabels=["A: known receiver","B: original pool","C: unknown receiver"],
               ylabel="Preserve/disrupt ROC-AUC",ylim=(0,1))
        ax.tick_params(axis="x",rotation=16,labelsize=8)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(fontsize=8)
    ax=axes[2]
    for j,source in enumerate(("TEP","HAI")):
        q=decomp[(decomp.source==source)&(decomp.role=="select")].set_index("measure")
        ax.bar(np.array([0,1])+(j-.5)*.32,
               [q.loc[k,"mean"] for k in ("receiver_contribution_difference","other_variables_contribution_difference")],
               .32,label=source,color=colors[("fit","select")[j]])
        ax.plot(2+(j-.5)*.32,q.loc["system_score_difference","mean"],marker="D",color=colors[("fit","select")[j]])
    ax.axhline(0,color="gray",lw=.8)
    ax.set(xticks=[0,1,2],xticklabels=["Receiver","Other variables","System total"],
           title="Original R contribution decomposition",ylabel="Mean disrupt minus preserve logit")
    ax.tick_params(axis="x",rotation=16,labelsize=8)
    ax.ticklabel_format(axis="y",style="sci",scilimits=(-2,2))
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(fontsize=8)
    fig.suptitle("Frozen R; A uses oracle location, B/C do not. SELECT is readout-unfitted, historically exposed.")
    fig.savefig(out/"readability.png",dpi=180)
    plt.close(fig)


def correlation_figures():
    out=D.parent/"innovation_correlation"
    t=pd.read_csv(out/"table1_public.csv")
    q=pd.read_csv(out/"table2_query.csv")
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    cols={"correlated innovation Z":"#267597","same-weight correlation off":"#697b84","same-weight correspondence shuffle":"#b56635"}
    x=np.arange(3)
    for j,(name,color) in enumerate(cols.items()):
        u=t[t.model==name].set_index("domain")
        axs[0,0].bar(x+(j-1)*.24,[u.loc[k,"AP"] for k in ("PSM","SWAT","SMD")],.24,color=color,label=name)
    axs[0,0].set(xticks=x,xticklabels=["PSM","SWaT","SMD (28)"],ylabel="Public AP",ylim=(0,1))
    axs[0,0].legend(fontsize=7)
    for ax,domain in zip((axs[0,1],axs[1,0]),("PSM","SWAT")):
        u=q[q.domain==domain].set_index("name")
        names=["Z","S","U","archived4c ordinary U"]
        ax.bar(range(4),[u.loc[k,"AP"] for k in names],color=["#267597","#697b84","#b56635","#9a8f79"])
        ax.set(xticks=range(4),xticklabels=["Z","Source S","Target U","4c replay"],ylim=(0,1),
               title=domain.replace("SWAT","SWaT")+" same QUERY",ylabel="AP")
        ax.tick_params(axis="x",rotation=12)
    m=pd.read_csv(out/"table3_mechanism.csv")
    m=m[(m.stage=="source")&(m.bank=="archived")&(m["end"]==191)]
    for j,control in enumerate(("on","off")):
        u=m[m.control==control].set_index("kind")
        axs[1,1].bar(np.arange(4)+(j-.5)*.32,[u.loc[k,"AUC"] for k in ("delay","weak","violation","legal")],.32,label=control)
    axs[1,1].axhline(.5,color="gray",ls="--",lw=.8)
    axs[1,1].set(xticks=range(4),xticklabels=["Delay","8-point weak","Violation","Legal/clean"],ylim=(0,1),
                 ylabel="Exposed-bank system AUC (end191)")
    axs[1,1].legend()
    for ax in axs.flat:ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Fixed parent and rank-two correlation: one development seed; no per-target score choice")
    fig.savefig(out/"results.png",dpi=180);plt.close(fig)
    moments=pd.read_csv(out/"normal_moments.csv")
    rep=pd.read_csv(out/"normal_repeatability.csv")
    fig,axs=plt.subplots(1,3,figsize=(15,4.7),layout="constrained")
    normal=moments[(moments.weighting=="unweighted")&(moments["mode"]==0)]
    groups=[("TEP","fit"),("TEP","select"),("HAI","fit"),("HAI","select")]
    for half,color in ((0,"#267597"),(1,"#b56635")):
        values=[]
        for source,role in groups:
            values.append(normal[(normal.source==source)&(normal.role==role)&(normal.half==half)].mean_outer_projection_share.iloc[0])
        axs[0].bar(np.arange(4)+(half-.5)*.32,values,.32,label="half "+str(half+1),color=color)
    axs[0].set(xticks=range(4),xticklabels=["TEP FIT","TEP SELECT","HAI FIT","HAI SELECT"],
               ylabel="Mean outer projection on total cross-second moment",title="Mean bias is not a normal factor")
    axs[0].tick_params(axis="x",rotation=20,labelsize=8);axs[0].legend(fontsize=8)
    r=rep[(rep.weighting=="unweighted")&(rep["mode"]==0)&(rep.structure=="centered_covariance")]
    axs[1].bar(range(4),[r[(r.source==s)&(r.role==v)].cosine.iloc[0] for s,v in groups],color="#267597")
    axs[1].set(xticks=range(4),xticklabels=["TEP FIT","TEP SELECT","HAI FIT","HAI SELECT"],
               ylabel="Early/late centered cross-covariance cosine",ylim=(-.1,1),title="Separated normal blocks")
    axs[1].tick_params(axis="x",rotation=20,labelsize=8)
    curve=pd.read_csv(out/"source_curve.csv")
    for source in ("TEP","HAI"):axs[2].plot(curve.step,curve[source],label=source)
    axs[2].set(xlabel="Source update",ylabel="SOURCE SELECT NLL / dimension",title="Parent unchanged; mapping trained")
    axs[2].legend()
    for ax in axs:ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Mode0 whitening coordinates, unweighted diagnostics; both modes and posterior weights remain in CSV")
    fig.savefig(out/"normal_diagnostics.png",dpi=180);plt.close(fig)

if "--innovation-correlation" in __import__("sys").argv:
    correlation_figures()
    raise SystemExit(0)

if "--readability" in __import__("sys").argv:
    readability_figures()
    raise SystemExit(0)


t = pd.read_csv(D / "table1_public.csv")
p = pd.read_csv(D / "paired_entity.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
domains = ["PSM", "SWAT", "SMD"]
x = np.arange(3)
for j, arm in enumerate(("A", "B", "G")):
    v = t[t.arm == arm].set_index("domain")
    ax[0].bar(
        x + (j - 1) * 0.23,
        [v.loc[d, "AP"] for d in domains],
        0.23,
        label={"A": "Normal source", "B": "Relation pairs", "G": "Generic pairs"}[arm],
    )
ax[0].set(
    xticks=x, xticklabels=["PSM", "SWaT", "SMD (28)"], ylabel="Public AP", ylim=(0, 1)
)
ax[0].legend(fontsize=8)
for arm, mark in (("A", "o"), ("B", "x"), ("G", "+")):
    d = p[
        (p.domain == "SMD") & (p.contrast == arm + " retention minus ordinary")
    ].sort_values("task")
    ax[1].plot(np.arange(len(d)), d.AP, marker=mark, ms=4, lw=0.8, label=arm)
ax[1].set(
    xticks=np.arange(28),
    xticklabels=d.task.str.replace("machine-", ""),
    ylabel="QUERY AP difference",
    xlabel="Every SMD machine, one matched seed",
)
ax[1].tick_params(axis="x", labelrotation=90, labelsize=7)
ax[1].axhline(0, color="gray", ls="--", lw=0.8)
ax[1].legend(title="Retained vs ordinary U", fontsize=8, title_fontsize=8)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(D / "learning_effects.png", dpi=180)
# Learning-dose supplement, with no new target result or deployed readout.
dd = D / "dose"
if (dd / "source_validation.csv").exists():
    s = pd.read_csv(dd / "source_validation.csv")
    states = ["initial", "A_880", "B_880", "P_880", "C_880"]
    labels = ["Parent", "Normal A", "Old dose B", "Pair only P", "Calibrated C"]
    fg, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ix = np.arange(len(states))
    for domain, color in (("TEP", "#3366aa"), ("HAI", "#bb6633")):
        for role, style in (("fit", "--"), ("select", "-")):
            u = (
                s[(s.domain == domain) & (s.role == role)]
                .set_index("state")
                .loc[states]
            )
            axes[0, 0].plot(
                ix,
                u.paired_win,
                style,
                marker="o",
                color=color,
                label=domain + " " + role.upper(),
            )
        n = (
            s[(s.domain == domain) & (s.role == "select")]
            .set_index("state")
            .loc[states]
        )
        axes[0, 1].plot(ix, n.normal_score_mean, marker="o", color=color, label=domain)
    axes[0, 0].set(
        ylabel="Paired system-score win rate",
        ylim=(0.5, 1),
        title="Fixed source pairs: FIT and separate SELECT",
    )
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(
        ylabel="Normal SELECT NLL (nats / dimension)",
        title="Normal-modeling cost at matched step 880",
    )
    axes[0, 1].legend(fontsize=8)
    for a in axes[0]:
        a.set_xticks(ix, labels, rotation=18, ha="right")
    z = pd.read_csv(dd / "interventions.csv")
    z = z[(z.arm == "C") & (z.group == "all")]
    for update, color in (("old_dose", "#777777"), ("calibrated", "#883399")):
        u = z[z["update"] == update].sort_values("attempt")
        axes[1, 0].plot(
            u.attempt,
            100 * u.relative_update_difference,
            marker="o",
            color=color,
            label="0.1" if update == "old_dose" else "Frozen calibrated dose",
        )
    axes[1, 0].set(
        yscale="log",
        xlabel="Actual C optimizer state before attempt",
        ylabel="Update difference / normal update (%)",
        title="Same Adam moments and batches; cloned updates",
    )
    axes[1, 0].legend(fontsize=8)
    m = pd.read_csv(dd / "mechanism.csv")
    m = m[
        (m.bank == "archived")
        & (m.stat == "score")
        & (m.contrast == "delay-propagated")
    ]
    for name, label in zip(states, labels):
        u = m[m.state == name].sort_values(["lag", "noise"])
        axes[1, 1].plot(np.arange(len(u)), u.auc, marker="o", label=label)
    axes[1, 1].set_xticks(
        np.arange(6), ["4/.04", "4/.4", "8/.04", "8/.4", "16/.04", "16/.4"]
    )
    axes[1, 1].set(
        ylabel="System delay AUC",
        xlabel="Physical lag / noise",
        title="Original delay versus legal propagation",
    )
    axes[1, 1].axhline(0.5, color="gray", ls="--", lw=0.8)
    axes[1, 1].legend(fontsize=7, ncol=2)
    for a in axes.flat:
        a.spines[["top", "right"]].set_visible(False)
    fg.savefig(D / "dose_learning.png", dpi=180)
# Same C880 and QUERY axes; source-only S is not relabeled as target adaptation.
cd = D / "c880"
if (cd / "entity.csv").exists():
    c = pd.read_csv(cd / "entity.csv")
    c["domain"] = c.task.where(~c.task.str.startswith("machine-"), "SMD")
    q = c[c.panel == "query"].groupby(["domain", "name"]).AP.mean()
    fg, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    colors = ["#666666", "#3377aa", "#aa3377", "#cc8833"]
    for ax, domain in zip(axes, ["PSM", "SWAT", "SMD"]):
        values = [q.loc[domain, n] for n in ("Z", "ordinary", "retain", "S")]
        ax.bar(np.arange(4), values, color=colors)
        ax.set_xticks(
            np.arange(4),
            ["C Z", "Ordinary U", "Retained U", "Source S"],
            rotation=22,
            ha="right",
        )
        ax.set(
            title={"SWAT": "SWaT", "SMD": "SMD (all 28)"}.get(domain, domain),
            ylabel="QUERY AP",
            ylim=(0, 1),
        )
        for j, v in enumerate(values):
            ax.text(j, v + 0.014, f"{v:.4f}", ha="center", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fg.suptitle("One fixed source checkpoint and seed; S has no target training")
    fg.savefig(D / "c880_query.png", dpi=180)
    pairs = pd.read_csv(D / "c880_paired_entity.csv")
    s = pairs[(pairs.domain == "SMD") & (pairs.panel == "query")]
    fg, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    for label, mark in [
        ("C retain minus C Z", "o"),
        ("C retain minus C ordinary", "x"),
        ("C retain minus S", "+"),
    ]:
        z = s[s.contrast == label].sort_values("task")
        ax.plot(np.arange(28), z.AP, marker=mark, lw=0.9, label=label)
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_xticks(
        np.arange(28), z.task.str.replace("machine-", ""), rotation=90, fontsize=8
    )
    ax.set(
        ylabel="Paired QUERY AP difference",
        xlabel="Every SMD machine; not independent training seeds",
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fg.savefig(D / "c880_smd_pairs.png", dpi=180)
    mech = pd.read_csv(D / "c880_mechanism_summary.csv")
    mech = mech[
        (mech.bank == "archived")
        & (mech.stat == "score")
        & (mech.contrast == "delay-propagated")
    ]
    fg, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    base = mech[(mech.target_group == "shared")].set_index("mode").auc
    x = np.arange(3)
    for j, mode in enumerate(("ordinary", "retain")):
        y = [
            mech[(mech.target_group == dom) & (mech["mode"] == mode)].auc.iloc[0]
            for dom in ("PSM", "SWAT", "SMD")
        ]
        ax.bar(x + (j - 0.5) * 0.28, y, 0.28, label=mode + " U", color=colors[j + 1])
    ax.axhline(base["Z"], color=colors[0], ls="--", label="C Z, shared source")
    ax.axhline(base["S"], color=colors[3], ls=":", label="S, measured once")
    ax.set(
        xticks=x,
        xticklabels=["PSM-adapted", "SWaT-adapted", "SMD-adapted (28)"],
        ylabel="Original-bank system delay AUC",
        ylim=(0, 1),
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fg.savefig(D / "c880_mechanism.png", dpi=180)


# New detector: deterministic architecture and fixed-score evidence, without a PDF.
X = D / "cross_background"
if (X / "METHOD.md").exists():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    matplotlib.rcParams["svg.hashsalt"] = "cross-background-v1"
    fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")
    ax.set(xlim=(0,14),ylim=(0,7));ax.axis("off")
    def box(x,y,w,h,text,color="#e6eff7"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.1",fc=color,ec="#35566f",lw=1))
        ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=10)
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=14,lw=1.2,color="#35566f"))
    box(.2,4.7,2.5,1.35,"Strict past H: 64 points\nlevel / scale retained\nshared fractional encoder")
    box(.2,2.25,2.5,1.4,"Arrived Y: 8 points\nraw-time sender blocks\nlags 0 / 4 / 8 / 16")
    box(3.25,3.7,3.0,1.8,"History-conditioned FRFT\nshared coordinate per window\nreceiver queries, sender keys\nself/lag0 masked; null allowed")
    box(7.0,3.7,2.6,1.8,"Shared variable fusion\nlearned variable pooling\n12,724 trainable parameters")
    box(10.4,3.85,3.2,1.5,"ONE detection logit s(H,Y)\nNo NLL, V or score fusion\nPublished at completed Y end", "#dceee6")
    arrow((2.7,5.2),(3.25,4.9));arrow((2.7,3.05),(3.25,4.2))
    arrow((6.25,4.6),(7.0,4.6));arrow((9.6,4.6),(10.4,4.6))
    box(3.2,.35,4.45,1.65,"Source classification, R or G\nreal normal: softplus(s)\nproxy disrupted: softplus(-s)\npreserve views: diagnostics only")
    box(8.2,.35,5.35,1.65,"U: source task + H/Y InfoNCE\nH-only and Y-only embeddings share detector maps\nactual time positives; disjoint-footprint negatives\nS: identical source continuation, no target forward")
    arrow((5.5,2),(5.5,3.7));arrow((10.3,2),(10.3,3.85))
    ax.text(.25,.7,"Conceptual inheritance:\nTimeRadar FRFT idea;\nindependent native detector",fontsize=9,color="#35566f")
    fig.suptitle("Cross-background proxy detector and temporal correspondence",fontsize=14)
    fig.savefig(X/"architecture.svg", metadata={"Date":None})
    svg=X/"architecture.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
    fig.savefig(X/"architecture.png",dpi=180)
    plt.close(fig)
if (X/"table2_query.csv").exists():
    t=pd.read_csv(X/"table2_query.csv")
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for ax,domain in zip(axs,("PSM","SWAT")):
        for arm,color in (("R","#246d8f"),("G","#b65a30")):
            v=t[(t.domain==domain)&(t.arm==arm)].set_index("name")
            ax.plot(range(3),[v.loc[k,"AP"] for k in ("Z","S","U")],marker="o",label=arm,color=color)
        ax.set(xticks=range(3),xticklabels=["Z","Source-only S","Target time U"],ylim=(0,1),
               title={"SWAT":"SWaT"}.get(domain,domain),ylabel="Same-QUERY AP")
        ax.spines[["top","right"]].set_visible(False);ax.legend()
    fig.suptitle("One development seed; U and S start independently from matching Z")
    fig.savefig(X/"query.png",dpi=180);plt.close(fig)
    c=pd.read_csv(X/"curve.csv")
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    for ax,metric in zip(axs,("loss","AUC")):
        for arm,color in (("R","#246d8f"),("G","#b65a30")):
            for source,style in (("TEP","-"),("HAI","--")):
                v=c[(c.arm==arm)&(c.source==source)]
                ax.plot(v.step,v[metric],ls=style,color=color,label=arm+" "+source)
        ax.set(xlabel="Source update",ylabel="SOURCE SELECT "+metric)
        ax.spines[["top","right"]].set_visible(False);ax.legend(fontsize=8)
    fig.savefig(X/"source_learning.png",dpi=180);plt.close(fig)
    m=pd.read_csv(X/"table3_mechanism.csv")
    z=m[(m.stage=="source")&(m.bank=="archived")&(m.scope=="system")]
    fig,ax=plt.subplots(figsize=(10,4.4),layout="constrained")
    kinds=["delay","weak","violation","legal"]
    for j,arm in enumerate(("R","G")):
        v=z[z.arm==arm].set_index("kind")
        ax.bar(np.arange(4)+(j-.5)*.32,[v.loc[k,"AUC"] for k in kinds],.32,label=arm)
    ax.axhline(.5,ls="--",color="gray",lw=.8)
    ax.set(xticks=range(4),xticklabels=["Delay / propagated","8-point weak / clean","Violation / legal","Legal / clean"],
           ylabel="Deployed system-score AUC",ylim=(0,1))
    ax.legend();ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Original exposed bank; legal-vs-clean AUC is not false-positive rate")
    fig.savefig(X/"mechanism.png",dpi=180);plt.close(fig)
