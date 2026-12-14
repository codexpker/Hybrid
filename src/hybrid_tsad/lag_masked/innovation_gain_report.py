"""Paired summaries from innovation_gain outputs. No model or label tuning."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

KEY = ["tag", "panel", "domain"]
UNIT = KEY + ["task", "file"]
DM = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr"]
DEFAULT = Path(
    "docs/experiments/lag_masked/range_restoration/innovation_read/read_gain"
)


def emit(root, key, frame):
    frame.to_csv(root / (key + ".csv"), index=False)


def mean_files(t, cols, extra=None):
    group = KEY + (extra or [])
    w = t.groupby(group + ["file"])[cols].mean().reset_index().groupby(group)
    return w[cols].mean().assign(files=w.size()).reset_index()


def controlled(src, root):
    rows = pd.concat(pd.read_csv(src / f"controlled_{m}.csv") for m in "BD")
    emit(root, "controlled", rows)
    emit(root, "cells", pd.concat(pd.read_csv(src / f"cells_{m}.csv") for m in "BD"))
    emit(
        root,
        "mechanisms",
        rows.drop(columns=["lag", "noise", "bank"])
        .groupby(["model", "level", "task"])
        .mean()
        .reset_index(),
    )
    # Resample backgrounds, never signs, views, or the four timings separately.
    # The timing banks reuse the same seeds across all six strata within bank.
    rng = np.random.default_rng(748936)
    groups = {}
    for model in "BD":
        r = pd.read_csv(src / f"records_{model}.csv.gz")
        for (level, bank, lag, noise), b in r.groupby(
            ["level", "bank", "lag", "noise"]
        ):
            weak = bank == -1
            name = "weak" if weak else "timing"
            k = (bank, lag, noise) if weak else (bank,)
            if k not in groups:
                groups[k] = rng.multinomial(96, [1 / 96] * 96, size=1000) / 96
            w = groups[k]
            for kind in ["", "_A2"]:
                out = []
                for path in ("own", "joint"):
                    a = b.pivot(index="record", columns="case", values=path + kind)
                    n = a[["0"] if weak else ["EE", "LL"]].values
                    p = a[["1", "-1"] if weak else ["EL", "LE"]].values
                    d = p[:, None, :, None] - n[None, :, None, :]
                    z = ((d > 0) + 0.5 * (d == 0)).mean((2, 3))
                    ref = rows[
                        (rows.model == model)
                        & (rows.level == level)
                        & (rows.bank == bank)
                        & (rows.lag == lag)
                        & (rows.noise == noise)
                        & (rows.task == ("both" if weak else "balanced"))
                    ]
                    np.testing.assert_allclose(
                        z.mean(), ref[path + kind + "_auc"].item(), atol=1e-10
                    )
                    out.append((w @ z * w).sum(1))
                yield (model, level, name, "A2" if kind else "end"), out[1] - out[0]


def report(src, root):
    root.mkdir(parents=True, exist_ok=True)

    def table(name):
        return pd.read_csv(src / (name + ".csv"))

    samples = {}
    for k, x in controlled(src, root):
        samples.setdefault(k, []).append(x)
    limits = []
    for key, arr in samples.items():
        lo, hi = np.quantile(np.mean(arr, axis=0), [0.025, 0.975])
        limits.append(dict(zip(["model", "level", "task", "read"], key), lo=lo, hi=hi))
    emit(root, "intervals", pd.DataFrame(limits))
    m = table("metrics")
    assert len(m) == 380 and m.AP_ROC_check.max() < 1e-8
    v = m.pivot(index=UNIT, columns="method", values=DM)
    v.columns = [f"{a}_{b}" for a, b in v.columns]
    for name in DM:
        v["delta_" + name] = v[name + "_joint"] - v[name + "_own"]
    z = v.reset_index()
    events = table("events").merge(
        table("rank"), on=["tag", "task", "panel", "start", "end"], validate="1:1"
    )
    events = events.merge(
        table("official_events"),
        on=["tag", "task", "panel", "start", "end"],
        validate="1:1",
    )
    assert len(events) == len(table("events"))
    assert table("edit_check").max_change.max() == 0
    np.testing.assert_allclose(
        events.dr, events.normal_rank + events.event_rank, atol=1e-12
    )
    attrib = []
    for key, x in events.groupby(UNIT):
        normal, event = np.average(
            x[["normal_rank", "event_rank"]], weights=x.n, axis=0
        )
        attrib.append(
            dict(
                zip(UNIT, key),
                normal_rank=normal,
                event_rank=event,
                events=len(x),
                improved=(x.dr > 0).sum(),
                better_mse=(x.gain > 0).sum(),
                missed_own=(x.hit0 == 0).sum(),
                missed_joint=(x.hit1 == 0).sum(),
            )
        )
    z = z.merge(pd.DataFrame(attrib), on=UNIT, validate="1:1")
    np.testing.assert_allclose(
        z.normal_rank + z.event_rank, z.delta_ROC_AUC, atol=1e-10
    )
    assert (z.domain == "SMD").sum() == 112
    norm = table("normal")
    prev = pd.read_csv(root.parent / "normal.csv")
    prev["tag"] = prev.cell + prev["mode"]
    norm = norm.merge(
        prev[["tag", "task", "suffix_skill"]], on=["tag", "task"], validate="1:1"
    )
    assert len(norm) == 66
    ch = table("channels")
    for h in ("ap", "roc"):
        ch["delta_" + h] = ch["joint_" + h] - ch["own_" + h]
    subs = (
        ch.groupby(UNIT)
        .agg(local_ap=("delta_ap", "mean"), local_roc=("delta_roc", "mean"))
        .reset_index()
    )
    z = z.merge(subs, on=UNIT, how="left")
    emit(root, "units", z)
    macro = mean_files(
        z, list(v.columns) + ["normal_rank", "event_rank", "local_ap", "local_roc"]
    )
    old = pd.read_csv(root.parent / "absolute.csv")
    old["tag"] = old.method + old.stage
    macro = macro.merge(
        old[old["read"] == "official"][KEY + DM[:4]].rename(
            columns={q: "official_" + q for q in DM[:4]}
        ),
        on=KEY,
        validate="1:1",
    )
    assert len(macro) == 16
    emit(root, "paired", macro)
    emit(root, "normal", norm)
    for name in [
        "prefix",
        "isolation",
        "gains",
        "metrics",
        "blocks",
        "official_groups",
        "edit_check",
    ]:
        emit(root, name, table(name))
    for name, t in [("channels", ch), ("events", events)]:
        t.to_csv(
            root / (name + ".csv.gz"),
            index=False,
            compression=dict(method="gzip", mtime=0),
        )
    emit(
        root,
        "subgroups",
        mean_files(table("gains"), ["gain", "skill", "median", "positive"], ["group"]),
    )
    blocks = []
    for key, b in table("blocks").groupby(KEY):
        q = b.dropna(subset=["ap"])
        a = b.dropna(subset=["late"])
        both = a[a.early > 0]
        blocks.append(
            dict(
                zip(KEY, key),
                pairs=len(b),
                late_clean=len(a),
                late_positive=(a.late > 0).sum(),
                early_positive=len(both),
                both_pos=(both.late > 0).sum(),
                early_median=b.early.median(),
                late_median=a.late.median(),
                mixed=len(q),
                win=(q.ap > 0).sum(),
                ap_median=q.ap.median(),
                rho=spearmanr(q.early, q.ap).statistic,
            )
        )
    emit(root, "persistence", pd.DataFrame(blocks))
    per = []
    for key, a in (
        z[z.domain == "SMD"].merge(norm, on=["tag", "domain", "task"]).groupby(KEY)
    ):
        per.append(
            dict(
                zip(KEY, key),
                wins=(a.delta_AP > 0).sum(),
                devices=len(a),
                median=a.delta_AP.median(),
                early_ap=spearmanr(a.early, a.delta_AP).statistic,
                late_ap=spearmanr(a.late, a.delta_AP).statistic,
                early_late=spearmanr(a.early, a.late).statistic,
            )
        )
    emit(root, "devices", pd.DataFrame(per))
    draw(src, root, events)
    stability(src, root, z, norm)
    for figure in [root / "events.svg", root / "persistence.svg"]:
        lines = figure.read_text(encoding="utf-8").splitlines()
        figure.write_text(
            "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8"
        )


def draw(src, root, events):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.hashsalt": "read-gain",
            "svg.fonttype": "none",
        }
    )
    q = events.query('domain=="PSM" & tag=="DZ" & panel=="query"').sort_values("dr")
    assert len(q) == 50
    fig, axes = plt.subplots(
        4,
        2,
        figsize=(12, 8.4),
        gridspec_kw={"height_ratios": [1, 1, 1, 0.78]},
        layout="constrained",
    )
    fig.suptitle(
        "PSM    /    What changes when the peer read is enabled?",
        fontsize=16,
        weight="bold",
    )
    for col, row in enumerate([q.iloc[-1], q.iloc[0]]):
        for i, tag in enumerate(["DZ", "DS", "DU"]):
            with np.load(src / (tag + ".npz")) as p:
                t, s, y, g = [p[k] for k in ["t", "s", "y", "gain"]]
            pad = max(12, int(row.n * 0.45))
            j = (t >= row.start - pad) & (t < row.end + pad)
            assert y[(t >= row.start) & (t < row.end)].all()
            ax = axes[i, col]
            for v, color, title in zip(s.T, ["#9b4c13", "#126279"], ["Own", "Joint"]):
                ax.plot(
                    t[j] - row.start,
                    v[j],
                    color=color,
                    label=title,
                    lw=1.4,
                    marker="." if row.n < 10 else None,
                )
            line = events[
                (events.tag == tag)
                & (events.panel == "query")
                & (events.task == "PSM")
                & (events.start == row.start)
            ].iloc[0]
            ax.set_title(
                f"{tag[-1]}    |    event rank   {line.rank0:.3f} → {line.rank1:.3f}",
                loc="left",
                fontsize=11,
            )
            if i == 0:
                axes[-1, col].plot(t[j] - row.start, g[j], color="#65458f")
                axes[-1, col].axhline(0, color="#526071", lw=0.8)
                axes[-1, col].set_title(
                    f"Z    |    mean G in event   {row.gain:+.3f}",
                    loc="left",
                    fontsize=11,
                )
            if col == 0:
                ax.set_ylabel("Residual score")
        for i, ax in enumerate(axes[:, col]):
            ax.axvspan(-0.5, row.n - 0.5, color="#f0ce78", alpha=0.27, lw=0)
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            ax.set_xlim(-pad, row.n + pad - 1)
            if i < 3:
                ax.set_xticklabels([])
        axes[-1, col].set_xlabel(f"Samples from event onset   (index {int(row.start)})")
    axes[-1, 0].set_ylabel("G")
    axes[0, 0].legend(frameon=False, loc="upper left", ncol=2)
    fig.savefig(root / "events.svg", metadata={"Date": None})
    fig.savefig(src / "events.png", dpi=130)
    plt.close(fig)


def stability(src, root, z, norm):
    import matplotlib.pyplot as plt

    d = z.query('tag=="DZ" & domain=="SMD" & panel=="public"').merge(
        norm, on=["tag", "task", "domain"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle(
        "SMD   /   Does a repeatable error reduction predict better rankings?",
        fontsize=14,
        weight="bold",
    )
    for idx, (ax, key, label) in enumerate(
        zip(
            axes,
            ["late", "delta_AP"],
            ["Late normal G", "Public AP change  (joint − own)"],
        )
    ):
        x = d.early
        y = d[key]
        ax.scatter(
            x,
            y,
            c=np.where(d.delta_AP > 0, "#126279", "#b35823"),
            edgecolor="white",
            lw=0.6,
            s=52,
            zorder=3,
        )
        ax.set_title(
            f"Spearman ρ = {spearmanr(x, y).statistic:.3f}     /     28 machines",
            fontsize=11,
            loc="left",
        )
        if idx:
            ax.axhline(0, color="#657286", lw=1)
            for i in [y.idxmin(), y.idxmax()]:
                ax.annotate(
                    d.loc[i, "task"],
                    (x[i], y[i]),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                )
        else:
            ax.plot([0, 0.66], [0, 0.66], "--", color="#8292a5", lw=1)
        ax.set_xlim(0, 0.67)
        ax.set_ylabel(label)
        ax.set_xlabel("Early normal G")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.2)
    fig.savefig(root / "persistence.svg", metadata={"Date": None})
    fig.savefig(src / "persistence.png", dpi=110)
    plt.close(fig)


def verify(root):
    """Recheck the distributed paired tables without restricted signals."""

    def t(k):
        return pd.read_csv(root / (k + ".csv"))

    u = t("units")
    m = t("metrics")
    e = pd.read_csv(root / "events.csv.gz")
    y = t("normal").dropna(subset=["early"])
    assert (y.first_late - y.last_early >= 192).all()
    assert (y.keep <= y.positive).all()
    assert (t("blocks").right - t("blocks").left == 703).all()
    assert t("edit_check").max_change.max() == 0
    assert (t("isolation")[["same_view_hidden", "past_self"]] == 0).all().all()
    assert len(u) == 190 and len(m) == 380 and len(y) == 62
    assert (
        u.groupby(KEY)
        .file.nunique()
        .loc[lambda x: x.index.get_level_values("domain") == "SMD"]
        == 28
    ).all()
    assert (e.end - e.start == e.n).all()
    np.testing.assert_allclose(e.normal_rank + e.event_rank, e.dr, atol=1e-10)
    for i, tag in enumerate(["own", "joint"]):
        v = m[m.method == tag].set_index(UNIT).sort_index()
        a = (
            e.assign(total=e.n * e["rank" + str(i)])
            .groupby(UNIT)[["total", "n"]]
            .sum()
            .sort_index()
        )
        assert a.index.equals(v.index)
        np.testing.assert_allclose(a.total / a.n, v.ROC_AUC, atol=1e-10)
        np.testing.assert_array_equal(a.n, v.positives)
        for k in DM:
            np.testing.assert_allclose(
                v[k], u.set_index(UNIT).sort_index()[k + "_" + tag], atol=1e-10
            )
    for k in DM:
        np.testing.assert_allclose(
            u[k + "_joint"] - u[k + "_own"], u["delta_" + k], atol=1e-10
        )
        v = mean_files(u, ["delta_" + k]).set_index(KEY).sort_index()
        np.testing.assert_allclose(
            v["delta_" + k],
            t("paired").set_index(KEY).sort_index()["delta_" + k],
            atol=1e-10,
        )
    np.testing.assert_allclose(
        u.delta_ROC_AUC, u.normal_rank + u.event_rank, atol=1e-10
    )
    c = t("controlled")
    assert len(c) == 144
    keys = ["model", "level", "task"]
    reduced = c.groupby(keys).mean(numeric_only=True)
    for k in ["own_auc", "joint_auc", "own_A2_auc", "joint_A2_auc", "g0", "g1"]:
        np.testing.assert_allclose(
            reduced[k], t("mechanisms").set_index(keys).sort_index()[k], atol=1e-10
        )
    print(
        "Verified",
        len(e),
        "event pairs,",
        len(u),
        "real units,",
        len(c),
        "controlled strata.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, nargs="?")
    p.add_argument("--output", type=Path, default=DEFAULT)
    args = p.parse_args()
    if args.source is not None:
        report(args.source, args.output)
    verify(args.output)
