"""Architecture and three results figures for the frozen TimeRadar manuscript."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


BLUE, TEAL, ORANGE, TEXT = "#246192", "#007F78", "#C26B2B", "#152B40"
DOMAINS = ["PSM", "SWaT", "SMD"]


def save(fig, folder, name):
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=260, facecolor="white",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def architecture(folder):
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    ax.set(xlim=(0, 10.5), ylim=(0, 4.1))
    ax.axis("off")

    def box(x, y, width, height, lines, color, fill):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle="round,pad=0.03,rounding_size=0.09", facecolor=fill,
                     ec=color, lw=1.2, zorder=2))
        ax.text(x + width/2, y + height/2, lines, ha="center", va="center", color=TEXT,
                fontsize=10, linespacing=1.35, zorder=3)

    def arrow(source, target, color=TEXT, dashed=False):
        ax.annotate("", target, source, arrowprops={"arrowstyle": "-|>", "color": color,
                    "linewidth": 1.25, "shrinkA": 0, "shrinkB": 0,
                    "linestyle": "--" if dashed else "-"}, zorder=1)

    box(.12, 2.72, 2.03, .70, "Current 100 points\nTen complementary copies", BLUE, "#E9F1F8")
    box(.12, 1.30, 2.03, .85, "Strictly past 256/512 points\n32-point patches\nPast level and dispersion", TEAL, "#E6F3F0")
    box(2.55, 2.65, 2.23, .85, "Official TimeRadar\nOrder, fractional transform\nand complex encoder", BLUE, "#E9F1F8")
    box(2.55, 1.24, 2.23, .97, "Project history encoder\nScales 1, 2, 4\nCausal time attention\nVariable attention", TEAL, "#E6F3F0")
    box(5.22, 1.96, 1.95, .93, "Project cross-attention\nCurrent queries read\npast tokens", TEAL, "#E6F3F0")
    box(7.64, 2.80, 2.69, .68, "Official decoder + inverse transform\nComplex history residual added", BLUE, "#E9F1F8")
    box(7.64, 1.57, 2.69, .69, "Cross-variable product deviation\nCurrent query/read vs past tokens", TEAL, "#E6F3F0")
    box(7.64, .26, 2.69, .78, "Unified endpoint score\nCalibrated variance\nand weighted deviation", TEXT, "#F4F7FA")
    arrow((2.15,3.07),(2.55,3.07)); arrow((2.15,1.73),(2.55,1.73)); arrow((4.78,2.94),(5.22,2.62))
    arrow((4.78,1.72),(5.22,2.12)); arrow((7.17,2.67),(7.64,3.06)); arrow((7.17,2.08),(7.64,1.93))
    arrow((8.97,1.57),(8.97,1.04))
    ax.plot([10.33,10.45,10.45],[3.12,3.12,.65], color=TEXT,lw=1.25)
    arrow((10.45,.65),(10.33,.65))
    ax.text(5.02,3.78,"SOURCE LEARNING",color=ORANGE,fontweight="bold",fontsize=9,ha="left")
    ax.text(7.64,3.78,"Clean copy MSE",color=ORANGE,fontsize=9,ha="left")
    arrow((8.4,3.71),(8.4,3.48),ORANGE,True)
    ax.text(5.22,.82,"Matched timing quartets",color=ORANGE,fontsize=9)
    arrow((7.03,.95),(7.87,1.57),ORANGE,True)
    save(fig, folder, "architecture")


def dot_panel(folder, name, title, comparisons, pairs, note):
    fig, axs = plt.subplots(1, 3, sharey=True, sharex=True, figsize=(10.6, .42*len(comparisons)+1.66))
    fig.subplots_adjust(left=.275, right=.988, bottom=.23, top=.79, wspace=.13)
    for domain, ax in zip(DOMAINS, axs):
        ax.axvline(0, color="#607486", lw=.9)
        ax.grid(axis="x", color="#DEEAEE", lw=.7)
        ax.set_axisbelow(True)
        for y,(text,key) in enumerate(comparisons):
            vals = pairs.get((*key,domain),[])
            mean = sum(vals)/len(vals) if len(vals) else None
            if mean is None:
                ax.annotate("NA", (.92,y), xycoords=("axes fraction","data"), ha="right", color="#687884")
                continue
            scale = 100
            if len(vals)>1:
                ax.plot([scale*v for v in vals], [y]*len(vals), "|", ms=7, alpha=.40, color=BLUE, zorder=3)
            ax.scatter(scale*mean, y, s=25, color=TEAL, edgecolors="white", linewidths=.4, zorder=4)
        ax.set_title(domain, loc="left", color=TEXT, fontweight="bold", fontsize=10)
        ax.set_yticks(range(len(comparisons)), [t for t,_ in comparisons])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(comparisons)-.5,-.5)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#A7B8C7")
    fig.text(.275,.93,title,weight="bold",color=TEXT,fontsize=12)
    fig.text(.275,.085,"AP difference (percentage points)",color=TEXT,fontsize=9)
    fig.text(.275,.015,note,color="#476479",fontsize=8.4)
    save(fig, folder, name)


def results(folder, pairs):
    for name, title, comps, note in [
        ("public", "Public common grid", [
            ("Full − official TimeRadar V", ("public","all","full","Z","official","archive")),
            ("Full − LEFT", ("public","all","full","Z","LEFT","archive")),
            ("Full − constant history", ("public","all","full","Z","null","Z"))],
         "Dots = domain means. SMD ticks = all 28 machines."),
        ("target", "Isolated QUERY", [
            ("Full U − Z", ("query","all","full","U","full","Z")),
            ("Full F − Z", ("query","qualified","full","F","full","Z")),
            ("Full F − normal-support update", ("query","qualified","full","F","full","normal")),
            ("Full F − official-start F", ("query","qualified","full","F","initial","F"))],
         "SMD ticks = 28 machines for U − Z and the same 10 eligible machines within each F contrast."),
        ("ablation", "Public common grid", [
            ("Full − own-variable history", ("public","all","full","Z","self_history","Z")),
            ("Full − fine scale only", ("public","all","full","Z","fine_history","Z")),
            ("Full − copy-only source", ("public","all","full","Z","copy","Z")),
            ("Full score − V-only", ("public","all","full","Z","full","V_only"))],
         "SMD ticks = all 28 machines. Structural controls were evaluated on PSM and SWaT.")
    ]:
        dot_panel(folder,name,title,comps,pairs,note)
