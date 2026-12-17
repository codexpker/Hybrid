"""Original vector illustrations and plots from frozen tabular results."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from tables import D, A, N, C, L, intervals, G, root, read, row
import numpy as np

ink = "#183348"
blue = "#3564A0"
te = "#00796D"
red = "#BA4C1D"
grey = "#687B8A"
grid = "#DBE4E7"
pale = "#EBF5F2"
ice = "#EFF4FA"
blush = "#FCECE2"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": grey,
        "axes.linewidth": 0.55,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "lines.linewidth": 1.1,
    }
)
out = root / "fig"
out.mkdir(exist_ok=True)


def save(fig, k):
    fig.savefig(
        out / (k + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def board(w, h):
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(0, h))
    ax.axis("off")

    def text(x, y, s, c=ink, size=8, b=False, ha="center"):
        ax.text(
            x,
            y,
            s,
            color=c,
            ha=ha,
            va="center",
            fontsize=size,
            weight="bold" if b else "regular",
        )

    def box(x, y, w, h, bg, edge="none"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=3",
                linewidth=0.65,
                edgecolor=edge,
                facecolor=bg,
            )
        )

    def arrow(x, y, X, Y, c=ink):
        ax.add_patch(
            FancyArrowPatch(
                (x, y),
                (X, Y),
                arrowstyle="-|>",
                shrinkA=0,
                shrinkB=0,
                color=c,
                lw=0.85,
                mutation_scale=7,
            )
        )

    return fig, ax, text, box, arrow


def motivation():
    f, a, t, b, arr = board(248, 134)
    xs = np.linspace(0, 1, 200)
    for j, (who, center) in enumerate([("Aligned", 0.33), ("Displaced", 0.55)]):
        x = 6 + 124 * j
        t(x + 54, 127, chr(97 + j) + ")  " + who, ink, 8, True)
        a.axvspan(x + 53, x + 85, 0.19, 0.83, color=ice)
        for y, loc, color in [(84, center, blue), (41, 0.62, te)]:

            def r(loc):
                return 22 * np.exp(-(((xs - loc) / 0.101) ** 2))

            a.plot(x + 108 * xs, y + r(loc), c=color, lw=1.5)
            if y == 41:
                a.plot(x + 108 * xs, y + r(center + 0.29), c=red, ls="--")
        t(x + 1, 109, "Peer", blue, 7, ha="left")
        t(x + 1, 65, "Receiver", te, 7, ha="left")
        a.plot([x + 108 * center] * 2, [81, 109], color=blue, lw=0.6, ls=":")
        arr(x, 29, x + 109, 29)
    t(124, 13, "Same receiver pulse, different peer-based expectations", ink, 7.8)
    save(f, "problem")


def method():
    f, a, t, b, arr = board(510, 275)
    # Colors identify access and parameter status.
    b(0, 87, 132, 188, ice)
    b(141, 87, 204, 188, pale)
    b(354, 87, 156, 188, ice)
    t(8, 263, "a   Measurements", ink, 9, True, "left")
    t(149, 263, "b   Lagged conditional read", ink, 9, True, "left")
    t(362, 263, "c   Shared prediction", ink, 9, True, "left")
    t(7, 245, "Receiver    6 of 12 visible", blue, 7.7, True, "left")
    x = np.linspace(0, 1, 192)
    for j, y in enumerate([221, 171, 150, 129]):
        v = (
            5 * np.sin(x * 19 + 2 * j)
            + 4 * np.cos(32 * x - j)
            + 6 * np.sin(60 * x + j) * np.exp(-(((x - 0.59) / 0.13) ** 2))
        )
        a.plot(x * 115 + 8, y + v, lw=0.9, c=blue if j == 0 else [te, red, grey][j - 1])
        if j == 0:
            for n in [0, 3, 4, 7, 9, 11]:
                a.add_patch(
                    Rectangle(
                        (8 + 115 * n / 12, y - 11),
                        115 / 12,
                        22,
                        facecolor="#BDCAD9",
                        edgecolor="white",
                        lw=0.6,
                        zorder=4,
                    )
                )
    t(7, 196, "Peers    all samples to T", te, 7.7, True, "left")
    a.plot([123, 123], [112, 188], lw=0.6, c=ink, ls=":")
    t(120, 105, "T", ink, 7, True)
    t(9, 104, "Exclude receiver", ink, 7.4, False, "left")
    arr(126, 221, 150, 221, blue)
    arr(126, 155, 150, 155, te)
    b(151, 211, 77, 33, "white", blue)
    t(189, 234, "Past term p", blue, 8, True)
    t(189, 220, "MMA code e")
    b(235, 211, 101, 33, "white", te)
    t(285, 234, "Query from e", te, 8, True)
    t(285, 220, "Group weights")
    arr(228, 227, 235, 227)
    t(153, 199, "Visible residuals, prefix of 160 samples", ink, 7.7, False, "left")
    b(151, 174, 185, 17, "white")
    t(243, 182, r"Support  $n$     Correlation  $\rho$     Slope  $\beta$", ink, 8)
    arr(190, 211, 190, 205, blue)
    t(197, 161, "Sender patches", ink, 7.6, True)
    for j, lag in enumerate([0, 8, 16]):
        t(163, 148 - 12 * j, str(lag), grey, 7)
        for i, c in enumerate([blue, te, "#A47737", red]):
            a.add_patch(Rectangle((190 + i * 13 - j * 8, 144 - 12 * j), 12, 8, fc=c))
    t(199, 105, "4 groups per lag", ink, 7.5)
    arr(244, 140, 252, 140)
    b(253, 110, 83, 53, "white", te)
    t(294, 153, "Keys, values", te, 8, True)
    t(294, 140, "+ relation bias", ink, 7.7)
    t(294, 128, "Softmax over", ink, 7.4)
    t(294, 118, "sender and lag", ink, 7.4)
    arr(295, 174, 295, 163, te)
    arr(336, 137, 361, 137, te)
    a.plot([190, 190, 431], [244, 249, 249], c=blue, lw=0.8)
    arr(431, 249, 431, 244, blue)
    a.plot([336, 340, 340, 337], [228, 228, 154, 154], c=te, lw=0.85)
    arr(340, 154, 336, 154, te)
    b(362, 210, 139, 34, "white", blue)
    t(431, 234, "Fixed inputs   p, e", blue, 8, True)
    t(431, 220, r"$p + H(e)$    diagnostic only")
    b(362, 165, 139, 35, "white", te)
    t(431, 190, r"$v=e+r$     restore scale of $e$", ink, 8)
    t(431, 175, r"Joint    $p+H(\mathrm{restore}(v,e))$", te, 8, True)
    b(362, 122, 139, 31, "white", te)
    t(431, 143, "Mix groups and project", te, 7.9, True)
    t(431, 131, "Read increment r", ink, 7.7)
    arr(432, 153, 432, 165, te)
    arr(432, 210, 432, 200, blue)
    t(432, 103, "Keep hidden side of each pair", ink, 7.8)
    b(0, 1, 300, 77, "#F3F4F5")
    b(309, 1, 201, 77, blush)
    t(8, 66, "d   Source continuation", ink, 8.8, True, "left")
    t(9, 50, "Fixed", blue, 8, True, "left")
    t(56, 50, "Encoder, point history, head, patch projection", size=7.8, ha="left")
    t(9, 36, "Learn", te, 8, True, "left")
    t(56, 36, "Read projections, groups and relation weights", size=7.8, ha="left")
    t(
        9,
        20,
        "Normal loss   +   recover the clean last patch from edited input",
        size=7.7,
        ha="left",
    )
    t(318, 66, "e   One score at arrival", ink, 8.8, True, "left")
    t(318, 49, "Observed versus joint prediction", size=7.9, ha="left")
    t(318, 34, "Endpoint error + patch cosine distance", red, 7.8, True, "left")
    t(318, 18, "Average over channels and five pairs", size=7.8, ha="left")
    arr(432, 96, 432, 78, red)
    save(f, "model")


def contrasts():
    f, axs = plt.subplots(1, 4, figsize=(7.1, 1.6), sharey=True)
    for j, (ax, k, lab) in enumerate(
        zip(axs, G, ["Path", "Peer access", "Update scope", "Auxiliary input"])
    ):
        ax.axvline(0, color=grey, ls=":", lw=0.75)
        for y, dom in enumerate(D[::-1]):
            r = row(C, domain=dom, comparison=k)
            z = intervals[
                (intervals.domain == dom)
                & (intervals.panel == "public")
                & (intervals.statistic == k)
                & (intervals.seed == "mean")
            ]
            if len(z) and z.lo.notna().all():
                ax.plot([100 * z.lo.iloc[0], 100 * z.hi.iloc[0]], [y, y], lw=1.6, c=ink)
            ax.scatter([r.AP * 100], [y], color=te, s=22, zorder=3)
            for i in range(3):
                ax.scatter(
                    [100 * r["AP_" + str(2025 + i)]],
                    [y + 0.22],
                    marker=["o", "^", "s"][i],
                    s=11,
                    color=red,
                    edgecolor="white",
                    lw=0.25,
                )
        ax.set_yticks(range(4), [N.get(x, x) for x in D[::-1]])
        ax.set_title(lab, fontsize=8.4, fontweight="bold", pad=5)
        ax.set_ylim(-0.39, 3.48)
        ax.margins(x=0.12)
        ax.set_xlabel(
            [
                "Time-G − Own-G",
                "Open − Time-G",
                "DN-Read − DN-All",
                "DN-Read − Clean-Read",
            ][j],
            fontsize=7.4,
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    f.subplots_adjust(wspace=0.24)
    save(f, "effects")


def dynamic():
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7, 1.81), gridspec_kw={"width_ratios": [1, 1.3]}
    )
    for i, cell in enumerate(["EE", "EL", "LE", "LL"]):
        x = i % 2 * 33
        y = 1 - i // 2
        t = np.arange(355, 384)
        for c, z, off in [(blue, 0, 8), (te, 1, 0)]:
            pulse = np.exp(-(((t - (379 - off + 3 * (cell[z] == "L"))) / 4) ** 2))
            a.plot(
                t - 355 + x,
                y + 0.52 - z * 0.41 + (0.35 - 0.07 * z) * pulse,
                c=c,
                lw=1.1,
            )
        a.text(
            x,
            y + 0.89,
            cell + "   " + ("coordinated" if i in [0, 3] else "shifted"),
            color=ink if i in [0, 3] else red,
            size=7.5,
        )
    a.axis("off")
    a.set_title("(a)  Balanced pulse templates", size=8.3, weight="bold")
    for j, k in enumerate(A):
        u = (
            L.query("arm==@k and task=='timing' and direction=='both'")
            .set_index("level")
            .auc
        )
        b.plot([u.system, u.local], [4 - j] * 2, c=grid, lw=3)
        for z, col, mark in [("local", blue, "o"), ("system", te, "s")]:
            b.scatter([u[z]], [4 - j], s=21, c=col, marker=mark, zorder=4)
    b.set_yticks(range(5), [N.get(k, k) for k in A[::-1]])
    b.set(xlim=(0.48, 0.94), ylim=(-0.48, 4.48))
    b.axvline(0.5, c=grey, ls=":")
    b.set_title("(b)  Timing AUC across receivers", size=8.3, weight="bold")
    b.set_xlabel("System (squares)       Receiver (circles)", size=7.7)
    fig.subplots_adjust(wspace=0.39)
    save(fig, "timing")


def events():
    df = read("v3_traces")
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 2.54), sharey=True, sharex="col")
    for i, (key, title, left, right) in enumerate(
        [
            ("PSM", "PSM", 60023, 64875),
            ("machine-3-3", "SMD   machine-3-3", 19349, 19830),
            ("sk_48", "SKAB   other/14", 571, 873),
        ]
    ):
        v = df[df.task == key]
        axes[0, i].set_title(title, size=8.4, fontweight="bold")
        for j, arm in enumerate(["Clean-Read", "DN-Read"]):
            a = axes[j, i]
            z = v[v.arm == arm]
            a.axvspan(left, right, fc="#F9E8D5")
            for k, c, ls in [
                ("own", grey, "--"),
                ("joint", blue, "-"),
                ("score", red, "-"),
            ]:
                a.plot(
                    (z["first"] + z.stop - 1) / 2,
                    z[k],
                    c=c,
                    ls=ls,
                    lw=0.85 if k != "score" else 1.12,
                    label=k,
                )
            a.set(
                ylim=(0, 1.04),
                yticks=[0, 0.5, 1],
                xlim=(z["first"].min(), z.stop.max()),
            )
            if i == 0:
                a.set_ylabel(arm, size=7.7)
            a.set_xticks([left, right])
            if j:
                a.set_xlabel("Sample index", size=7.3)
    axes[0, 2].legend(
        handles=axes[0, 2].lines,
        loc="lower center",
        bbox_to_anchor=(-0.72, -1.99),
        ncol=3,
        frameon=False,
        labels=["Own residual", "Joint residual", "Deployment score"],
        fontsize=7.6,
    )
    fig.subplots_adjust(hspace=0.12, wspace=0.11)
    save(fig, "events")


if __name__ == "__main__":
    for fn in [motivation, method, contrasts, dynamic, events]:
        fn()
