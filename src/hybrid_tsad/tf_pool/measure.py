"""After the three seals, join the public labels once per record."""

import time
import multiprocessing as mp
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve, average_precision_score
from ..lag_masked.fusion_evaluate import RAW, events, labels, subset_metrics
from ..tf_multiscale.measure import DOC, entries, block_ap, contributions, rates
from ..conditional_response.campaign import wait
from .common import ROOT, YEARS, folder, read, write, digest
from .scores import ALL, PRIMARY, TF
from .stats import (
    save,
    add_mean,
    MEAN,
    N,
    FOCUS,
    DOMAINS,
    contrasts,
    interval,
    seed_values,
)


def load():
    datasets = {}
    from .common import V3

    coverage = pd.read_csv(V3 / "release/panels.csv").set_index("task")
    panels = []
    grouped = defaultdict(list)
    for year in YEARS:
        d = folder(year)
        assert read(d / "verified.json")["seal"] == digest(d / "seal.json")
        seal = read(d / "seal.json")
        assert seal["stamp"] == digest(d / "frozen.json")
        cols = seal["columns"]
        for name, _, p, file in entries("Z"):
            a, b = p["public"]
            f = d / "scores" / (name + ".npy")
            assert digest(f) == seal["tasks"][name]["sha"]
            dom = (
                "SKAB"
                if name.startswith("sk_")
                else ("SMD" if name.startswith("machine-") else name)
            )
            if dom != "SKAB":
                file = name
            if name not in datasets:
                y = (
                    pd.read_csv(RAW / file, sep=";").anomaly.to_numpy()
                    if dom == "SKAB"
                    else labels(name)
                )[a:b] > 0
                assert len(y) == b - a
                valid = np.unique(y).size == 2
                datasets[name] = dict(
                    y=y, domain=dom, file=file, start=a, included=valid
                )
                if valid:
                    grouped[dom, file].append(name)
            z = np.load(f).T.copy()
            assert z.shape[1] == b - a
            datasets[name][year] = dict(zip(cols, z))
            panels.append(
                dict(
                    seed=year,
                    domain=dom,
                    file=file,
                    task=name,
                    start=a,
                    end=b,
                    n=b - a,
                    included=datasets[name]["included"],
                    incomplete=int(coverage.loc[name, "incomplete"]),
                )
            )
    save("panels", panels)
    assert len(datasets) == 67 and len(grouped) == 63
    result = {k: t for k, t in datasets.items() if t["included"]}
    assert len(result) == 64
    for (dom, file), keys in grouped.items():
        for key in keys:
            t = result[key]
            t["weight"] = 1 / (len(keys) * sum(j == dom for j, f in grouped))
            y = t["y"]
            onset = np.zeros_like(y)
            recovery = np.zeros_like(y)
            for i, j in events(y):
                onset[i : min(i + 32, j)] = True
                recovery[j : j + 192] = True
            t["masks"] = dict(
                normal=~y,
                onset=onset,
                sustain=y & ~onset,
                recovery=recovery & ~y,
                fault=y,
            )
        for seed in YEARS:
            y = np.concatenate([result[k]["y"] for k in keys])
            s = np.concatenate([result[k][seed][TF] for k in keys])
            ids = np.flatnonzero(~y)
            high = np.zeros_like(y)
            high[
                ids[np.argsort(-s[ids], kind="stable")[: int(np.ceil(len(ids) * 0.05))]]
            ] = True
            i = 0
            for k in keys:
                j = i + len(result[k]["y"])
                result[k][seed]["top"] = high[i:j]
                i = j
    return result


def strikes(x):
    spans = events(x)
    return dict(
        alarms=int(x.sum()),
        over=x.mean(),
        longest=max([j - i for i, j in spans] + [0]),
        initial=int(np.argmax(~x)) if not x.all() else len(x),
    )


def compute(arg):
    year, m = arg
    rows, ev, profile, swat = [], [], [], []
    cut = TH[year][m]
    for name, t in TASKS.items():
        y = t["y"]
        a = t["start"]
        s = t[year][m].astype(float)
        key = dict(seed=year, model=m, domain=t["domain"], file=t["file"], task=name)
        r = subset_metrics(np.arange(len(s)), s, y.astype(int), 0, len(s))
        fp, tp, _ = roc_curve(y, s)
        rows.append(
            dict(**key, **r, tpr5=np.interp(0.05, fp, tp), **rates(s[~y], s[y], cut))
        )
        ranks = rankdata(s) / len(y)
        parts = contributions(y, s) * t["weight"]
        other = []
        for i, j in events(y):
            h = min(i + 32, j)
            k = min(i + 191, j)
            on = ranks[i:h].mean()
            ev.append(
                dict(
                    **key,
                    start=a + i,
                    end=a + j,
                    length=j - i,
                    rank=ranks[i:j].mean(),
                    onset=on,
                    ap=parts[i:j].sum(),
                    early=parts[i:h].sum(),
                    mid=parts[h:k].sum(),
                    late=parts[k:j].sum(),
                    hit=(s[i:j] > cut).mean(),
                    on_hit=(s[i:h] > cut).mean(),
                )
            )
            if name == "SWAT":
                if a + i != 722828:
                    other.append(on)
                else:
                    assert a + j == 758728 and not y[j : j + 192].any()
                    keep = np.ones_like(y)
                    keep[i:j] = False
                    swat.append(
                        dict(
                            seed=year,
                            model=m,
                            AP=r["AP"],
                            AP_without=average_precision_score(y[keep], s[keep]),
                            whole=ranks[i:j].mean(),
                            onset=on,
                            sustained=ranks[h:j].mean(),
                            prefix=ranks[h:k].mean(),
                            full=ranks[k:j].mean(),
                            recovery=ranks[j : j + 192].mean(),
                            **strikes(s[j : j + 192] > cut),
                        )
                    )
        if name == "SWAT":
            assert len(other) == 34
            swat[-1]["other_onsets"] = np.mean(other)
        if m not in PRIMARY + ("W", "W1"):
            continue
        for phase, v in dict(t["masks"], top=t[year]["top"]).items():
            if not v.any():
                continue
            row = dict(
                **key,
                phase=phase,
                n=v.sum(),
                score=s[v].mean(),
                rank=ranks[v].mean(),
                sd=s[v].std(),
                over=(s[v] > cut).mean(),
            )
            if m in ("A1", "B2", "B3", "B2-end"):
                for k in ("proto", "Eo", "Ej", "bo", "bj"):
                    x = t[year][("A1" if m == "A1" else "B2") + "." + k][v].astype(
                        float
                    )
                    row[k] = x.mean()
                    row[k + "_sd"] = x.std()
                    row[k + "_p95"] = np.quantile(x, 0.95)
                inc = s[v] - t[year]["B2"][v] if m in ("B3", "B2-end") else np.zeros(1)
                row.update(
                    weak=inc.mean(), weak_sd=inc.std(), weak_p95=np.quantile(inc, 0.95)
                )
            profile.append(row)
    print(year, m, flush=True)
    return rows, ev, profile, swat


def draw(arg):
    seed, m = arg
    return np.stack(
        [block_ap(TASKS[d]["y"], TASKS[d][seed][m], W[d]) for d in ("PSM", "SWAT")]
    )


def merge(items):
    return pd.DataFrame([r for part in items for r in part])


def summarize(results):
    records, ev, profiles, swat = map(merge, zip(*results))
    save("records", records)
    save("swat", add_mean(swat, ["model"]))
    save("profile_records", profiles)
    keys = ["seed", "model", "domain", "phase"]
    numeric = profiles.columns.difference(keys + ["n", "task", "file"])
    v = profiles.copy()
    v[numeric] = v[numeric].mul(v.n, axis=0)
    per = v.groupby(keys + ["file"])[[*numeric, "n"]].sum(min_count=1)
    per[numeric] = per[numeric].div(per.n, axis=0)
    save("profiles", add_mean(per.groupby(keys).mean().reset_index(), keys[1:]))
    cols = [
        "AP",
        "ROC_AUC",
        "VUS_PR",
        "VUS_ROC",
        "tpr5",
        "fpr5",
        "tpr_at",
        "source_fpr",
        "source_tpr",
    ]
    keys = ["seed", "model", "domain"]
    units = records.groupby(keys + ["file"])[cols].mean().reset_index()
    assert len(units) == 63 * len(ALL) * 3
    unit = add_mean(units, keys[1:] + ["file"])
    save("units", unit)
    domain = unit.groupby(keys, as_index=False)[cols].mean()
    save("metrics", domain)
    sk = unit[unit.domain == "SKAB"].groupby(["seed", "model"]).source_fpr
    save(
        "skab",
        sk.agg(
            low="min",
            median="median",
            high="max",
            at90=lambda s: (s >= 0.9).sum(),
            at95=lambda s: (s >= 0.95).sum(),
            at99=lambda s: (s >= 0.99).sum(),
            all_over=lambda s: (s == 1).sum(),
        ).reset_index(),
    )
    assert ev.groupby(keys[:2]).size().eq(462).all()
    assert ev[ev.domain == "PSM"].groupby(keys[:2]).size().eq(71).all()
    assert abs(ev.ap - ev.early - ev.mid - ev.late).max() < 1e-11
    totals = ev.groupby(keys).ap.sum()
    actual = units.groupby(keys).AP.mean()
    np.testing.assert_allclose(totals, actual, atol=1e-12)
    idx = ["domain", "file", "task", "start", "end", "length"]
    ev["bucket"] = pd.cut(
        ev.length, [0, 32, 191, np.inf], labels=["short", "medium", "long"]
    ).astype(str)
    parts = ev.groupby(keys + ["bucket"], as_index=False).agg(
        events=("ap", "size"),
        ap=("ap", "sum"),
        early=("early", "sum"),
        mid=("mid", "sum"),
        late=("late", "sum"),
        rank=("rank", "mean"),
        onset=("onset", "mean"),
    )
    save("length_phase", add_mean(parts, keys[1:] + ["bucket"]))
    event = add_mean(
        ev[ev.model.isin(PRIMARY)],
        ["model", *idx],
        ["rank", "onset", "ap", "early", "mid", "late", "hit", "on_hit"],
    )
    base = event[event.model == TF].set_index(["seed", *idx])
    assert len(base) == 4 * 462
    save("events", event)
    focus = event[
        event.file.isin(
            [
                "machine-1-7",
                "machine-2-1",
                "valve2/3.csv",
                "other/5.csv",
                "valve1/8.csv",
            ]
        )
    ]
    save("cases", focus)
    prior = pd.read_csv(DOC / "preserved_own_read/by_file.csv")
    prior = (
        prior[(prior.panel == "public") & prior.arm.isin(["DN-Read", "G-M0"])]
        .rename(columns={"arm": "model"})
        .replace({"model": {"G-M0": "Time-Generic"}})
    )
    prior = add_mean(
        prior[["seed", "domain", "model", "file", "AP"]], ["model", "domain", "file"]
    )
    tab = pd.concat([unit, prior]).pivot(
        index=["seed", "domain", "file"], columns="model", values="AP"
    )
    assert not tab.isna().any().any()
    save("unit_ap", tab.reset_index())
    gap = []
    for (s, d), h in tab.groupby(level=[0, 1]):
        for m in PRIMARY:
            gap.append(
                dict(
                    seed=s,
                    domain=d,
                    model=m,
                    DN=h["DN-Read"].mean(),
                    generic=h["Time-Generic"].mean(),
                    vs_DN=(h[m] - h["DN-Read"]).mean(),
                    vs_generic=(h[m] - h["Time-Generic"]).mean(),
                    recovered=(h[m] - h[TF]).mean() / (h["DN-Read"] - h[TF]).mean()
                    if d in FOCUS
                    else np.nan,
                )
            )
    save("historical", gap)
    return tab


def summarize_draws(tab, blocks):
    output = []
    focus = {}
    for d in DOMAINS:
        by = {}
        for m in ALL:
            if d in FOCUS:
                vals = [tab.loc[str(y), d][m].values for y in YEARS]
                by[m] = seed_values(vals)
            else:
                by[m] = seed_values(
                    [blocks[f"{y}_{m}"][int(d == "SWAT")] for y in YEARS]
                )
        for seed in [*map(str, YEARS), MEAN]:
            vals = {k: v[seed] for k, v in by.items()}
            h = tab.loc[seed, d]
            points = {(m, b): v for m, b, v in contrasts({m: h[m] for m in ALL})}
            for m, b, z in contrasts(vals):
                diff = points[m, b]
                bs = z[W[d]].mean(1) if d in FOCUS else z
                row = dict(
                    seed=seed,
                    domain=d,
                    model=m,
                    reference=b,
                    delta=diff.mean(),
                    **interval(bs),
                )
                if d in FOCUS:
                    focus.setdefault((seed, m, b), []).append((diff.mean(), bs))
                    if b != "self":
                        pos = diff.clip(lower=0)
                        row.update(
                            wins=(diff > 0).sum(),
                            losses=(diff < 0).sum(),
                            ties=(diff == 0).sum(),
                            median=diff.median(),
                            top3=pos.nlargest(3).sum() / pos.sum()
                            if pos.sum() > 0
                            else np.nan,
                            without37=diff.drop("machine-3-7").mean()
                            if d == "SMD"
                            else np.nan,
                        )
                output.append(row)
    for (seed, m, b), values in focus.items():
        point, dist = zip(*values)
        output.append(
            dict(
                seed=seed,
                domain="focus",
                model=m,
                reference=b,
                delta=np.mean(point),
                **interval(np.mean(dist, 0)),
            )
        )
    save("paired_ap", output)


if __name__ == "__main__":
    for y in YEARS:
        wait(folder(y) / "verified.json")
    start = time.monotonic()
    TH = {y: read(folder(y) / "frozen.json")["thresholds"] for y in YEARS}
    TASKS = load()
    rng = np.random.default_rng(121802)
    W = {}
    for d, n in [("SMD", 28), ("SKAB", 33)]:
        W[d] = rng.integers(n, size=(N, n))
    for d in ("PSM", "SWAT"):
        n = (len(TASKS[d]["y"]) + 1023) // 1024
        W[d] = rng.multinomial(n, np.ones(n) / n, size=N)
    args = [(y, m) for y in YEARS for m in ALL]
    with mp.get_context("fork").Pool(14) as pool:
        values = pool.map(compute, args, chunksize=1)
        print("metrics", time.monotonic() - start)
        p = ROOT / "blocks.npz"
        if not p.exists():
            future = pool.map_async(draw, args, chunksize=1)
        tab = summarize(values)
        if not p.exists():
            np.savez(p, **{f"{y}_{m}": v for (y, m), v in zip(args, future.get())})
        summarize_draws(tab, dict(np.load(p)))
    write(ROOT / "measure.json", dict(seconds=time.monotonic() - start))
    print("complete")
