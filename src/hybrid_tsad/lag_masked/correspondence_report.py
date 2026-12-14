"""Rebuild public summaries from sealed endpoint tables and prior full-precision CSVs."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

DEST = Path(
    "docs/experiments/lag_masked/range_restoration/innovation_read/correspondence"
)
METRICS = ["AP", "ROC_AUC", "VUS_PR", "VUS_ROC", "tpr5", "fpr", "tpr", "event_rank"]
TAGS = ["Z", "BaseS", "RelationS", "GenericS", "BaseU", "RelationU", "GenericU"]


def report(root):
    p = root / "tables"

    def get(k):
        return pd.read_csv(p / (k + ".csv"))

    def save(name, t):
        t.to_csv(DEST / (name + ".csv"), index=False)

    def read(f):
        return json.loads(f.read_text(encoding="utf8"))

    saved = []
    for kind in ["real", "syn"]:
        for file in sorted((root / kind).glob("*.json")):
            saved.append(dict(kind0=kind, source=file.stem, **read(file)))
    (DEST / "calibration.json").write_text(
        json.dumps(saved, indent=2) + "\n", encoding="utf8"
    )
    jobs = []
    curve = []
    for tag in [
        "GenericS",
        "RelationS",
        "RelationU",
        "GenericU",
        "SynBase",
        "SynRelation",
    ]:
        r = root / tag
        job = read(r / "done.json")
        jobs.append(job)
        for line in (r / "curve.jsonl").read_text().splitlines():
            data = json.loads(line)
            for i, pair in enumerate(data.pop("aux", [])):
                data[f"loss{i}"], data[f"gap{i}"] = pair
            curve.append(dict(tag=tag, **data))
    c = pd.DataFrame(curve)
    assert len(jobs) == 6 and c.groupby("tag").step.max().eq(2000).all()
    for family in ["Relation", "Generic"]:
        a, b = [next(x for x in jobs if x["tag"] == family + s) for s in "SU"]
        assert (
            all(
                a[k] == b[k]
                for k in ["plan", "parent", "pairs", "scale", "weight", "config"]
            )
            and not a["target"]
            and b["target"]
        )
    assert len(set(job["target"] for job in jobs if job["target"])) == 1
    save("training", pd.DataFrame(jobs))
    save("curves", c)
    save("pair_audit", get("pair_audit"))
    save("intervals", get("intervals"))
    assert get("pair_audit").pairs.sum() == 3 * (4000 + 256)
    h = pd.concat([pd.read_csv(path) for path in sorted(p.glob("hold_*.csv"))])
    assert len(h) == 34
    save("heldout", h)
    for k in ["weak", "timing", "prediction"]:
        df = get(k)
        save(k, df)
        group = {
            "weak": ["arm", "bank", "level", "read", "sign"],
            "timing": ["arm", "level", "read"],
            "prediction": ["arm"],
        }[k]
        table = (
            df.groupby(group)
            .mean(numeric_only=True)
            .drop(columns=["seed", "lag", "noise", "bank", "cut"], errors="ignore")
            .reset_index()
        )
        save(k + "_macro", table)
        if k == "weak":
            save(
                "noise",
                df.groupby(group + ["noise"])
                .mean(numeric_only=True)
                .drop(columns=["seed", "lag", "cut"])
                .reset_index(),
            )
        if k != "prediction":
            ref = pd.read_csv(DEST.parent / (k + ".csv"))
            ref = ref[ref.arm == "D"]
            keys = ["lag", "noise", "level", "bank", "read"] + (
                ["sign"] if k == "weak" else []
            )
            rows = df[df.arm == "SynZ"].merge(ref, on=keys, validate="1:1")
            assert len(rows) == len(ref)
            np.testing.assert_allclose(rows.auc_x, rows.auc_y, atol=1e-10)
    if not (p / "metrics.csv").exists():
        return
    m = get("metrics")
    assert m.AP_ROC_check.max() < 1e-8
    assert len(m) == 4 * 64 + 3 * 7
    save("metrics", m)
    a = m[m.panel == "public"]
    names = ["tag", "domain"]
    units = a.groupby(names + ["file"])[METRICS].mean().reset_index()
    summary = units.groupby(names)[METRICS].mean().reset_index()
    prior = pd.read_csv(DEST.parent / "absolute.csv")
    prior = prior[(prior["read"] == "official") & (prior.panel == "public")]
    orig = prior[prior.method == "original"].assign(tag="original")
    for k in METRICS[:4]:
        np.testing.assert_allclose(
            summary.query("tag=='Z'").set_index("domain")[k].sort_index(),
            prior.query("method=='D'").set_index("domain")[k].sort_index(),
            atol=1e-8,
        )
    save(
        "public",
        pd.concat([summary, orig[names + METRICS]]).sort_values(["domain", "tag"]),
    )
    save("public_units", units)
    spreads = []
    for domain, t in units.groupby("domain"):
        d = t.pivot(index="file", columns="tag", values=METRICS)
        for new, ref in [
            ("RelationS", "BaseS"),
            ("RelationS", "GenericS"),
            ("RelationS", "Z"),
            ("GenericS", "BaseS"),
        ]:
            for metric in METRICS[:5]:
                diff = d[metric][new] - d[metric][ref]
                top = diff.clip(lower=0)
                spreads.append(
                    dict(
                        domain=domain,
                        comparison=new + "-" + ref,
                        metric=metric,
                        n=len(diff),
                        mean=diff.mean(),
                        median=diff.median(),
                        win=(diff > 0).sum(),
                        tie=(diff == 0).sum(),
                        loss=(diff < 0).sum(),
                        top3=top.nlargest(3).sum() / top.sum()
                        if top.sum() > 0 and len(diff) > 3
                        else np.nan,
                    )
                )
    save("spread", pd.DataFrame(spreads))
    q = m[m.panel == "query"].copy()
    assert q.events.eq(50).all()
    save("query", q)
    pairs = []
    for method, b in q.groupby("method"):
        v = b.set_index("tag")[METRICS]
        for left, right in [
            ("RelationU", "BaseU"),
            ("RelationU", "GenericU"),
            ("RelationS", "BaseS"),
            ("GenericU", "BaseU"),
        ] + [
            (arm + "U", ref)
            for arm in ["Base", "Relation", "Generic"]
            for ref in [arm + "S", "Z"]
        ]:
            pairs.append(
                dict(
                    method=method,
                    contrast=left + "-" + right,
                    **(v.loc[left] - v.loc[right]),
                )
            )
        for t in ["Base", "Generic"]:
            pairs.append(
                dict(
                    method=method,
                    contrast="RelationUS-" + t + "US",
                    **(
                        v.loc["RelationU"]
                        - v.loc["RelationS"]
                        - v.loc[t + "U"]
                        + v.loc[t + "S"]
                    ),
                )
            )
    save("effects", pd.DataFrame(pairs))
    matched = pd.read_csv(DEST.parent / "read_gain" / "paired.csv")
    for tag in ("Z", "BaseS", "BaseU"):
        previous = matched[
            (matched.domain == "PSM")
            & (matched.panel == "query")
            & (matched.tag == "D" + tag[-1])
        ].iloc[0]
        for readout in ("own", "joint", "official"):
            vals = q[(q.tag == tag) & (q.method == readout)].iloc[0]
            for col in METRICS[:4]:
                ref = previous[
                    col + "_" + readout if readout != "official" else "official_" + col
                ]
                np.testing.assert_allclose(vals[col], ref, atol=1e-8)
    v = q.pivot(index="tag", columns="method", values=METRICS)
    save(
        "peer_effect",
        pd.DataFrame({k: v[k].joint - v[k].own for k in METRICS}).reset_index(),
    )
    e = get("events")
    e.to_csv(
        DEST / "events.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
    ev = e[e.panel == "query"].pivot(
        index=["start", "end", "length"], columns=["tag", "method"], values="rank"
    )
    pe = pd.DataFrame({t: ev[t].joint - ev[t].own for t in TAGS})
    flat = ev.copy()
    flat.columns = ["_".join(pair) for pair in flat.columns]
    pd.concat([flat, pe.add_suffix("_read")], axis=1).reset_index().to_csv(
        DEST / "psm_events.csv", index=False
    )
    parts = get("rank_parts")
    assert len(parts) == 350
    side = []
    for tag, b in parts.groupby("tag"):
        b = b.set_index(["start", "end", "length"]).loc[ev.index]
        for name in ["own", "joint"]:
            np.testing.assert_allclose(b[name], ev[tag][name], atol=1e-10)
        d = np.average(
            b[["normal_side", "event_side"]],
            weights=ev.index.get_level_values("length"),
            axis=0,
        )
        np.testing.assert_allclose(
            d.sum(), v.ROC_AUC.joint[tag] - v.ROC_AUC.own[tag], atol=1e-10
        )
        if tag in ("Z", "BaseS", "BaseU"):
            r = (
                matched.query("domain=='PSM' and panel=='query'")
                .set_index("tag")
                .loc["D" + tag[-1]]
            )
            np.testing.assert_allclose(d, [r.normal_rank, r.event_rank], atol=1e-10)
        side.append(dict(tag=tag, normal_side=d[0], event_side=d[1], net=d.sum()))
    save("rank_parts", parts)
    save("read_rank", pd.DataFrame(side))
    erows = []
    for tag in TAGS:
        for k in ["own", "joint", "official"]:
            np.testing.assert_allclose(
                np.average(ev[tag][k], weights=ev.index.get_level_values("length")),
                q[(q.tag == tag) & (q.method == k)].ROC_AUC.item(),
            )
        d = pe[tag]
        base = pe["Base" + tag[-1]] if tag != "Z" else pe.Z
        old = base < 0
        erows.append(
            dict(
                tag=tag,
                n=len(d),
                positive=(d > 0).sum(),
                negative=(d < 0).sum(),
                tie=(d == 0).sum(),
                median=d.median(),
                mean=d.mean(),
                prior_harmed=old.sum(),
                mitigated=(d[old] > base[old]).sum(),
                restored=(d[old] >= 0).sum(),
                new_harm=((d < 0) & ~old).sum(),
                change_on_harmed=(d - base)[old].mean(),
            )
        )
    save("events_summary", pd.DataFrame(erows))
    details = []
    for tag, ref in [
        ("RelationU", "BaseU"),
        ("RelationU", "GenericU"),
        ("RelationU", "RelationS"),
        ("BaseU", "BaseS"),
        ("RelationS", "BaseS"),
    ]:
        diff = ev[tag].official - ev[ref].official
        pos = diff.clip(lower=0)
        details.append(
            dict(
                pair=tag + "-" + ref,
                improved=(diff > 0).sum(),
                ties=(diff == 0).sum(),
                worse=(diff < 0).sum(),
                median=diff.median(),
                mean=diff.mean(),
                top3=pos.nlargest(3).sum() / pos.sum() if pos.sum() > 0 else np.nan,
            )
        )
    save("event_deltas", pd.DataFrame(details))
    b = get("banks")
    assert b.groupby("tag").size().to_dict() == dict(
        BaseS=67, RelationS=72, GenericS=72, RelationU=1, GenericU=1
    )
    assert b.groupby("tag").model.nunique().eq(1).all() and b.error.notna().all()
    save("banks", b)
    b["windows"] = b.stop - b.start
    cost = b.groupby("tag")[["windows", "seconds"]].sum()
    cost["windows_per_s"] = cost.windows / cost.seconds
    save("inference", cost.reset_index())
    costs = get("cost")
    tags = {read(t)["model"]: t.stem for t in (root / "holdout").glob("*.json")}
    costs["tag"] = costs.model.map(tags)
    assert costs.tag.nunique() == len(tags) == 10
    save("holdout_cost", costs.sort_values("tag"))
    syn = []
    for tag in ("SynBase", "SynRelation"):
        info = read(root / "mechanism" / (tag + "2025") / "done.json")
        assert tags[info["model"]] == tag
        syn.append(dict(tag=tag, **info))
    save("synthetic_cost", pd.DataFrame(syn))

    draw()


def draw():
    """All events and machines. The two panels use distinct axes and populations."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    ev = pd.read_csv(DEST / "psm_events.csv")
    units = pd.read_csv(DEST / "public_units.csv")
    u = units[units.domain == "SMD"].pivot(index="file", columns="tag", values="AP")
    assert len(ev) == 50 and len(u) == 28
    mint, amber, ink = "#00756C", "#BC5024", "#162D45"
    with mpl.rc_context(
        {
            "svg.hashsalt": "read-2025",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.edgecolor": "#BBC9D1",
        }
    ):
        fig, (a, b) = plt.subplots(
            1, 2, figsize=(11.6, 5.05), gridspec_kw={"width_ratios": [1, 1.22]}
        )
        fig.subplots_adjust(left=0.075, right=0.97, bottom=0.24, top=0.79, wspace=0.31)
        fig.text(
            0.047,
            0.935,
            "Does the correspondence objective preserve anomalous evidence?",
            size=15,
            weight="bold",
        )
        for ax in [a, b]:
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E6EBEE")
            ax.tick_params(length=0, pad=5)
        a.set_title(
            "PSM   /   50 QUERY events after adaptation",
            loc="left",
            pad=14,
            weight="bold",
            size=10,
        )
        b.set_title(
            "SMD   /   28 machines after source continuation",
            loc="left",
            pad=14,
            weight="bold",
            size=10,
        )
        x, y = ev.BaseU_read * 100, ev.RelationU_read * 100
        lo = min(x.min(), y.min()) - 3
        hi = max(x.max(), y.max()) + 3
        a.plot([lo, hi], [lo, hi], color="#768A9D", ls="--", lw=1)
        a.axvline(0, color="#B0BEC8", lw=0.9)
        a.axhline(0, color="#B0BEC8", lw=0.9)
        a.scatter(
            x,
            y,
            c=np.where(y >= x, mint, amber),
            s=23,
            alpha=0.8,
            edgecolor="white",
            lw=0.4,
        )
        a.set(
            xlim=(lo, hi),
            ylim=(lo, hi),
            xlabel="Base-U    ·    joint minus own (percentile points)",
            ylabel="Relation-U    ·    joint minus own",
        )
        for t, offset in [(33987, (-8, -23)), (72423, (7, 7)), (78365, (-9, 11))]:
            i = ev.index[ev.start == t].item()
            a.annotate(
                str(t),
                (x[i], y[i]),
                xytext=offset,
                textcoords="offset points",
                fontsize=8,
                ha="right" if offset[0] < 0 else "left",
                va="center",
                arrowprops={"arrowstyle": "-", "color": ink, "lw": 0.65},
            )
        diff = (u.RelationS - u.BaseS).sort_values()
        b.bar(
            range(len(diff)),
            100 * diff,
            color=np.where(diff > 0, mint, amber),
            width=0.76,
        )
        b.set_xticks(
            range(len(diff)),
            [k.removeprefix("machine-") for k in diff.index],
            rotation=90,
            fontsize=7,
        )
        b.axhline(0, color="#768A9D", lw=0.8)
        b.set(
            ylabel="Public AP difference (points)",
            xlabel="Machine    ·    Relation-S minus Base-S",
        )
        fig.text(
            0.047,
            0.077,
            "Left    Each dot compares the same event against normal points. Above the diagonal, the contribution of reading peers increased.",
            fontsize=8.5,
        )
        fig.text(
            0.047,
            0.035,
            "Right    Each bar compares the official score on one machine. Teal indicates a positive change and orange a negative change.",
            fontsize=8.5,
        )
        fig.savefig(DEST / "paired.svg", metadata={"Date": None})
        plt.close(fig)
        svg = DEST / "paired.svg"
        svg.write_text(
            "\n".join(
                line.rstrip() for line in svg.read_text(encoding="utf8").splitlines()
            )
            + "\n",
            encoding="utf8",
        )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
