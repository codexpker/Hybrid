"""Paired diagnostics for the four predeclared time readouts. No model calls."""

import argparse
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .weak_readout import OLD, GRID, READ, SHA, STRATA, digest

N = 1024
LEVEL = ("receiver", "system")
KEY = ["strength", "duration", "level", "readout"]
OUT = Path("docs/experiments/lag_masked/range_restoration/weak_readout")


def scores(data, ids):
    # Leading dimensions are optional conditions, then records, then features.
    c = data[..., :32].reshape(*data.shape[:-1], 8, 4)
    return np.stack([c[..., np.arange(len(ids)), ids[:, 1], :], data[..., 32:36]], -2)


def auc_parts(pos, neg):
    """Placements with midranks. Retain both roles of each paired background."""
    a, b = np.sort(neg), np.sort(pos)
    hit = (a.searchsorted(pos) + a.searchsorted(pos, "right")) / (2 * len(a))
    reject = 1 - (b.searchsorted(neg) + b.searchsorted(neg, "right")) / (2 * len(b))
    return hit.mean(), hit + reject - 2 * hit.mean()


def metrics(pos, neg, threshold):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    v = np.r_[pos, neg]
    auc, influence = auc_parts(pos, neg)
    diff = pos - neg
    hit, fa = pos > threshold, neg > threshold
    stats = dict(
        auc=auc,
        ap=average_precision_score(y, v),
        fpr=fa.mean(),
        tpr=hit.mean(),
        net=hit.mean() - fa.mean(),
        paired_win=((diff > 0) + 0.5 * (diff == 0)).mean(),
        shift=diff.mean(),
        median=np.median(diff),
        clean_sd=np.std(neg, ddof=1),
        paired_sd=np.std(diff, ddof=1),
        clean_mean=neg.mean(),
        edit_mean=pos.mean(),
        gained=(hit & ~fa).mean(),
        lost=(fa & ~hit).mean(),
    )
    return stats, np.stack(
        [
            influence,
            fa - fa.mean(),
            hit - hit.mean(),
            (hit - hit.mean()) - (fa - fa.mean()),
        ]
    )


def ci(z):
    # Training seeds share every background. Average them first. Independent strata.
    return (
        1.96 * np.sqrt(z.var(axis=-1, ddof=1).sum(axis=0) / z.shape[-1]) / len(STRATA)
    )


def explain(x, ids):
    i = np.arange(len(ids))
    c = x[..., :32].reshape(*x.shape[:-1], 8, 4)
    recv = c[..., i, ids[:, 1], :]
    rem = c.sum(-2) - recv
    signed = x[..., i, 36 + ids[:, 1]]
    absolute = x[..., i, 44 + ids[:, 1]]
    cos = recv[..., 0] - absolute
    return recv, rem, signed, absolute, cos


def summarize(root, out):
    out.mkdir(exist_ok=True, parents=True)

    def save(name, rows):
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)

    rows, old_rows, cuts, stages, receipts, seeds = [], [], [], [], [], []
    differences = np.zeros((6, len(GRID), 2, 4, 4, N))
    a_inputs = []
    for seed in SHA:
        base = root / str(seed)
        info = json.loads((base / "receipt.json").read_text())
        assert SHA[seed] == info["checkpoint"] and seed == info["seed"]
        receipts.append({k: v for k, v in info.items() if k != "hashes"})
        fit = []
        for k in range(6):
            assert info["hashes"][k] == digest(base / f"{k}.npz")
            with np.load(base / f"{k}.npz") as d:
                fit.append(scores(d["fit"], d["fit_ids"]))
        fit = np.concatenate(fit)
        assert len(fit) == 6 * 2048 and np.isfinite(fit).all()
        rank = math.ceil(0.95 * (len(fit) + 1))
        cutoff = np.sort(fit, axis=0)[rank - 1]
        for h, level in enumerate(LEVEL):
            for b, name in enumerate(READ):
                cuts.append(
                    dict(
                        seed=seed,
                        level=level,
                        readout=name,
                        fit=len(fit),
                        rank=rank,
                        threshold=cutoff[h, b],
                        fit_fpr=(fit[:, h, b] > cutoff[h, b]).mean(),
                    )
                )
        for k, (lag, sigma) in enumerate(STRATA):
            d = np.load(base / f"{k}.npz")
            group = dict(lag=lag, sigma=sigma)
            key = dict(seed=seed, **group)
            if seed == 2025:
                for label, first, n, ids in [
                    ("fit", 31000000 + 10000 * k, 384, "fit_ids"),
                    ("test", 41000000 + 10000 * k, 384, "ids"),
                ] + [(b, f, n, b + "_ids") for b, f, n in OLD]:
                    for i, (sender, receiver) in enumerate(d[ids]):
                        seeds.append(
                            dict(
                                **group,
                                role=label,
                                record=i,
                                generator_seed=first + i,
                                generated=n,
                                start=n - 192,
                                stop=n,
                                sender=sender,
                                receiver=receiver,
                            )
                        )
            for bname, _, _ in OLD:
                ids = d[bname + "_ids"]
                y = scores(d[bname + "_weak"], ids)
                x = scores(d[bname + "_clean"], ids)
                for h, level in enumerate(LEVEL):
                    for b, name in enumerate(READ):
                        met, _ = metrics(y[:, h, b], x[:, h, b], cutoff[h, b])
                        old_rows.append(
                            dict(
                                **key,
                                bank=bname,
                                level=level,
                                readout=name,
                                n=len(x),
                                **met,
                            )
                        )
            ids = d["ids"]
            if seed == 2025:
                a_inputs.append(ids)
            assert np.array_equal(ids, a_inputs[k])
            data = d["test"].astype(np.float64)
            d.close()
            assert data.shape == (37, N, 52) and np.isfinite(data).all()
            vals = scores(data, ids)
            recv, rem, signed, absolute, cos = explain(data, ids)
            for j, (a, span) in enumerate(GRID):
                cell = dict(**key, strength=a, duration=span)
                for h, level in enumerate(LEVEL):
                    for b, name in enumerate(READ):
                        clean, edit = vals[[0, j + 1], :, h, b]
                        met, infl = metrics(edit, clean, cutoff[h, b])
                        differences[k, j, h, b] += infl / len(SHA)
                        if (a, span) == (0.35, 8):
                            truth = np.repeat([0, 1], N)
                            assert (
                                abs(
                                    met["auc"]
                                    - roc_auc_score(truth, np.r_[clean, edit])
                                )
                                < 1e-12
                            )
                        rows.append(
                            dict(
                                **cell,
                                level=level,
                                readout=name,
                                n=N,
                                threshold=cutoff[h, b],
                                **met,
                            )
                        )
                for b, name in enumerate(READ):
                    dr = recv[j + 1, :, b] - recv[0, :, b]
                    other = rem[j + 1, :, b] - rem[0, :, b]
                    ds = vals[j + 1, :, 1, b] - vals[0, :, 1, b]
                    np.testing.assert_allclose(ds, (dr + other) / 8, atol=2e-6)
                    stages.append(
                        dict(
                            **cell,
                            readout=name,
                            receiver=dr.mean(),
                            rest_sum=other.mean(),
                            own_contribution=dr.mean() / 8,
                            system=ds.mean(),
                            own_rms=np.sqrt(np.mean(dr**2)),
                            rest_rms=np.sqrt(np.mean(other**2)),
                            signed_endpoint=(signed[j + 1] - signed[0]).mean(),
                            abs_endpoint=(absolute[j + 1] - absolute[0]).mean(),
                            cosine_endpoint=(cos[j + 1] - cos[0]).mean(),
                            clean_signed_sd=signed[0].std(ddof=1),
                            pred_endpoint_shift=a * sigma
                            - (signed[j + 1] - signed[0]).mean(),
                        )
                    )
    save("inputs", seeds)
    save("identity", receipts)
    save("thresholds", cuts)
    save("attribution", stages)
    legacy = pd.DataFrame(old_rows)
    save("archive_check", legacy)
    check_archive(legacy, out)
    df = pd.DataFrame(rows)
    assert len(df) == 3 * 6 * 36 * 8 and len(legacy) == 3 * 6 * 3 * 8
    metrics_list = list(met)
    save("strata", df)
    avg = df.groupby(["seed"] + KEY, sort=False)[metrics_list].mean().reset_index()
    for m in ["auc", "ap", "fpr", "tpr", "net"]:
        avg["delta_" + m] = avg[m] - avg.groupby(["seed"] + KEY[:-1], sort=False)[
            m
        ].transform("first")
    save("runs", avg)
    summary = avg.groupby(KEY, sort=False)[list(avg.columns)[5:]].agg(["mean", "std"])
    summary.columns = [
        m if col == "mean" else m + "_seed_sd" for m, col in summary.columns
    ]
    summary = summary.reset_index()
    assert list(summary[KEY].itertuples(index=False, name=None)) == [
        (*p, h, b) for p in GRID for h in LEVEL for b in READ
    ]
    for q, v in [
        ("", differences),
        ("delta_", differences - differences[:, :, :, 0:1]),
    ]:
        for i, m in enumerate(["auc", "fpr", "tpr", "net"]):
            e = ci(v[..., i, :]).ravel()
            summary[q + m + "_lo"] = summary[q + m] - e
            summary[q + m + "_hi"] = summary[q + m] + e
    save("summary", summary)
    save("primary", summary.query("strength==0.35 and duration==8"))
    save(
        "normal_rates",
        df.query("strength==0.35 and duration==8")[
            [
                "seed",
                "lag",
                "sigma",
                "level",
                "readout",
                "n",
                "threshold",
                "fpr",
                "clean_mean",
                "clean_sd",
            ]
        ],
    )
    print(
        summary.query("strength==0.35 and duration==8")[
            KEY[2:]
            + ["auc", "ap", "fpr", "tpr", "delta_auc", "delta_auc_lo", "delta_auc_hi"]
        ].to_string(index=False)
    )


def check_archive(legacy, out):
    """Reproduce each stored AUC before macro averaging."""
    parent = OUT.parent
    first = pd.read_csv(parent / "sealed/mechanism.csv")
    first = first.query("arm=='C' and mode=='Z'").assign(seed=2025)
    others = pd.read_csv(parent / "confirmation/sealed/mechanism.csv").query("arm=='C'")
    ref = pd.concat([first, others[others.seed != 2025]]).query("comparison=='weak-clean'").copy()
    ref["level"] = ref.unit.replace({"known_receiver_diagnostic": "receiver"})
    keys = ["seed", "bank", "lag", "noise", "level"]
    comp = (
        legacy.query("readout=='endpoint'")
        .rename(columns={"sigma": "noise"})
        .merge(ref[keys + ["AUC"]], on=keys, validate="one_to_one")
    )
    assert len(comp) == 108
    comp["abs_error"] = (comp.auc - comp.AUC).abs()
    assert comp.abs_error.max() <= 2 / 96**2
    comp[keys + ["auc", "AUC", "abs_error"]].rename(
        columns={"auc": "recomputed", "AUC": "archived"}
    ).to_csv(out / "archive_reproduction.csv", index=False)


def draw(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.lines import Line2D

    df = pd.read_csv(out / "summary.csv")
    p = df.query("strength==0.35 and duration==8")
    colors = ("#3c5069", "#057c79", "#bc581c", "#7457a2")
    names = ("Endpoint", "Mean of 16", "Top 4 of 16", "Mean of 32")
    markers = ("o", "s", "^", "D")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
            "text.color": "#182c3d",
            "axes.labelcolor": "#182c3d",
            "axes.edgecolor": "#9aaeb7",
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
        }
    )

    def finish(f, name):
        f.savefig(out / (name + ".png"), dpi=180, facecolor="white")
        plt.close(f)

    f, axs = plt.subplots(2, 4, figsize=(13.3, 5.2))
    f.subplots_adjust(
        left=0.115, bottom=0.17, top=0.77, hspace=0.73, wspace=0.30, right=0.98
    )
    f.text(
        0.02, 0.933, "A weak shift at the window endpoint", fontsize=17, weight="bold"
    )
    f.text(
        0.02,
        0.865,
        "Eight samples at +0.35 innovation SD    /    Means and sample SD over three training runs",
    )
    for i, h in enumerate(LEVEL):
        q = p.query("level==@h").set_index("readout").loc[list(READ)]
        for j, m in enumerate(("auc", "ap", "fpr", "tpr")):
            a = axs[i, j]
            a.axvline(0.5 if j < 2 else 0.05, ls="--", color="#939a96", lw=0.9)
            for k, (_, r) in enumerate(q.iterrows()):
                a.errorbar(
                    r[m],
                    3 - k,
                    xerr=r[m + "_seed_sd"],
                    color=colors[k],
                    fmt=markers[k],
                    capsize=3,
                    ms=6,
                )
            a.set_ylim(-0.5, 3.5)
            a.set_yticks(range(4), names[::-1] if not j else [""] * 4)
            a.tick_params(axis="y", length=0)
            if j >= 2:
                a.xaxis.set_major_formatter(PercentFormatter(1, 1))
            a.set_title(
                ("Known receiver" if i == 0 else "System")
                + "   /   "
                + ("ROC-AUC", "AP", "FPR", "TPR")[j],
                fontsize=10,
            )
            a.grid(axis="y", color="#e8eef1", lw=0.65)
    for j in range(4):
        lo = min(a.get_xlim()[0] for a in axs[:, j])
        hi = max(a.get_xlim()[1] for a in axs[:, j])
        for a in axs[:, j]:
            a.set_xlim(lo, hi)
            a.set_xticks(np.linspace(lo + (hi - lo) * 0.08, hi - (hi - lo) * 0.08, 3))
            if j < 2:
                a.xaxis.set_major_formatter(
                    matplotlib.ticker.FormatStrFormatter("%.3f")
                )
    f.text(
        0.02,
        0.038,
        "Dashed lines mark chance ranking or the nominal 5% calibration level. AP uses equal class counts. Only the system is position-blind.",
        fontsize=9,
    )
    finish(f, "primary")
    legend = [
        Line2D([], [], color=c, marker=m, label=s)
        for c, m, s in zip(colors, markers, names)
    ]
    for v, cond, xlabel, name in [
        ("strength", "duration==8", "Shift (innovation SD) at duration 8", "strength"),
        ("duration", "strength==0.35", "Duration in samples at +0.35 SD", "duration"),
    ]:
        f, axs = plt.subplots(2, 3, figsize=(12, 6.5))
        f.subplots_adjust(
            left=0.085, right=0.98, bottom=0.16, top=0.805, hspace=0.48, wspace=0.28
        )
        f.text(0.03, 0.935, xlabel, weight="bold", fontsize=16)
        f.legend(
            handles=legend,
            loc="upper center",
            ncol=4,
            frameon=False,
            bbox_to_anchor=(0.5, 0.91),
        )
        for j, m in enumerate(["auc", "ap", "tpr"]):
            for i, h in enumerate(LEVEL):
                a = axs[i, j]
                for b, r in enumerate(READ):
                    g = df.query(cond).query("level==@h and readout==@r").sort_values(v)
                    x = np.arange(len(g))
                    a.plot(x, g[m], color=colors[b], marker=markers[b], ms=4, lw=1.5)
                    a.fill_between(
                        x,
                        g[m] - g[m + "_seed_sd"],
                        g[m] + g[m + "_seed_sd"],
                        color=colors[b],
                        alpha=0.095,
                    )
                a.axhline(0.5 if j != 2 else 0.05, ls="--", lw=0.8, color="gray")
                a.set_xticks(x, [f"{s:g}" for s in g[v]])
                a.set_title(
                    ("Receiver" if not i else "System")
                    + "   /   "
                    + ["ROC-AUC", "AP", "TPR"][j],
                    fontsize=11,
                )
                a.grid(axis="y", lw=0.55, color="#e1e7eb")
                if j == 2:
                    a.yaxis.set_major_formatter(PercentFormatter(1, 1))
        f.text(
            0.03,
            0.04,
            "Shading spans one training-run SD. Vertical scales vary by panel. Interval lengths are in samples. Thresholds use only independent normal simulations.",
            fontsize=9,
        )
        finish(f, name)

    f, axs = plt.subplots(2, 4, figsize=(15, 7.4))
    f.subplots_adjust(
        left=0.075, right=0.982, bottom=0.14, top=0.86, wspace=0.18, hspace=0.4
    )
    f.text(
        0.035,
        0.95,
        "Does longer aggregation recover the weak shift?",
        fontsize=17,
        weight="bold",
    )
    f.text(
        0.035,
        0.898,
        "ROC-AUC   /   Mean of three matched runs, equal weight per lag and noise stratum. Outlines mark the original test.",
    )
    for i, level in enumerate(LEVEL):
        for j, m in enumerate(READ):
            a = axs[i, j]
            g = df.query("level==@level and readout==@m").pivot(
                index="strength", columns="duration", values="auc"
            )
            a.imshow(
                g.values,
                cmap="Blues",
                vmin=0.498,
                vmax=0.565,
                aspect="auto",
                origin="lower",
            )
            a.set_xticks(range(6), g.columns)
            a.set_yticks(range(6), g.index if j == 0 else [chr(32)] * 6)
            if not j:
                a.set_ylabel(("Known receiver" if not i else "System") + "\nShift (SD)")
            a.set_title(names[j] if not i else "")
            a.add_patch(
                plt.Rectangle((2.5, 1.5), 1, 1, fill=False, lw=2, color="#b74314")
            )
            for row, col in np.ndindex(g.shape):
                v = g.values[row, col]
                a.text(
                    col,
                    row,
                    f"{v:.4f}",
                    fontsize=8,
                    ha="center",
                    va="center",
                    color="white" if v > 0.535 else "#102a3b",
                )
    f.text(0.5, 0.059, "Duration in samples", ha="center")
    finish(f, "grid")
    f, axs = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    f.subplots_adjust(left=0.14, right=0.97, bottom=0.21, top=0.76, wspace=0.13)
    f.text(
        0.035,
        0.925,
        "Normal false positives depend on the background",
        fontsize=16,
        weight="bold",
    )
    f.text(
        0.035,
        0.85,
        "One threshold per model, score and level. Calibration pools the six normal conditions.",
    )
    rates = pd.read_csv(out / "normal_rates.csv")
    for j, lev in enumerate(LEVEL):
        a = axs[j]
        for sig, color, yoff, marker in [
            (0.04, colors[1], 0.1, "o"),
            (0.4, colors[2], -0.1, "s"),
        ]:
            g = (
                rates.query("level==@lev and sigma==@sig")
                .groupby(["readout", "seed"])
                .fpr.mean()
                .unstack()
                .loc[list(READ)]
            )
            a.errorbar(
                g.mean(axis=1),
                3 - np.arange(4) + yoff,
                xerr=g.std(axis=1),
                fmt=marker,
                color=color,
                capsize=3,
                label=f"Innovation SD {sig}",
            )
        a.set_xlim(0, 0.105)
        a.set_yticks(range(4), names[::-1])
        a.axvline(0.05, color="gray", ls="--", lw=0.85)
        a.xaxis.set_major_formatter(PercentFormatter(1, 0))
        a.set_title(["Known receiver", "System"][j], fontsize=11)
        a.set_xlabel("Normal window false positive rate")
        a.grid(axis="y", color="#e1e8ec")
    axs[0].legend(
        loc="upper center", bbox_to_anchor=(1.07, -0.18), ncol=2, frameon=False
    )
    finish(f, "normal")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/weak_readout"))
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    summarize(args.root, args.out)
    draw(args.out)
