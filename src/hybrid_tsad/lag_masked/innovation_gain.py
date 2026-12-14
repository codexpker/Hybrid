"""Frozen whole-read bypass on matched footprints (no optimizer or target selection)."""

import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from .innovation_train import OUT, load
from .innovation_mechanism import network
from .model import evaluation_masks
from .guided_score import context, fit, score, constants
from .guided_metrics import compare
from .interval_relation import sample, setup
from . import propagation_timing as timing
from .weak_readout import STRATA
from .fusion_evaluate import read, assess, labels, SK, RAW
from .fusion_normal import skblocks
from .data import digest, gather

DEST = Path("results/lag_masked_gain_v1")


def save(name, rows):
    pd.DataFrame(rows).to_csv(DEST / (name + ".csv"), index=False)


def endpoints(o, j):
    # [window, mask pair, variable, time]
    a, b = o.mean(1), j.mean(1)
    return np.stack(
        [
            a[..., -1] ** 2,
            b[..., -1] ** 2,
            (a[..., -8:] ** 2 - b[..., -8:] ** 2).mean(-1),
            (o[..., -1] ** 2 - j[..., -1] ** 2).mean(1),
        ],
        -1,
    )


def own_only(m, w, mask):
    v = w.mT.unflatten(-1, (12, 16)).masked_fill(mask[..., None], 0)
    p = m.read.history(v.flatten(-2), (~mask).repeat_interleave(16, -1))
    return (
        m.head(m.encoder(v, output_hidden_states=False).last_hidden_state).flatten(-2)
        + p
    )


def bypass(m, w, masks):
    return torch.stack(
        [
            torch.where(
                h.repeat_interleave(16, -1), own_only(m, w, h), own_only(m, w, ~h)
            )
            for mask in masks
            for h in [mask.expand(len(w), -1, -1)]
        ],
        1,
    )


def obs(r, x, masks):
    ab = r[..., -1].abs().mean(1)
    return (
        r[..., -32:].flip(-1).cumsum(-1)[..., constants(x.device)[2]],
        context(x.mT, masks.repeat_interleave(16, -1)),
        ab,
        ab,
    )


def to_gpu(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


@torch.no_grad()
def synthetic(cell):
    setup(2025)
    timing.BANKS = (*timing.BANKS, ("confirm", 2026135000, 2026136000))
    timing.CLEAN = (*timing.CLEAN, 2026137000)
    root = OUT / "mechanism" / (cell + "2025")
    m, sha = network(cell, 2025)
    assert read(root / "done.json")["model"] == sha
    masks = evaluation_masks(8, "cuda")
    # Same normal scale fit for bypass. No timing or weak labels.
    chunks = []
    for k in range(6):
        parts = []
        for w in to_gpu(sample("scale", k)[0]).split(96):
            parts.append(obs(w.mT[:, None] - bypass(m, w, masks), w, masks)[:2])
        chunks.append(tuple(map(torch.cat, zip(*parts))))
    pars = fit(tuple(torch.stack(a, 1).flatten(0, 1) for a in zip(*chunks)))
    rows = []
    for k, (lag, sig) in enumerate(STRATA):
        ref = np.load(root / f"{k}.npz")
        for bank in [-1, 0, 1, 2]:
            if bank >= 0:
                cells, perm, *_ = timing.inputs(bank, lag, sig)
                rec = perm.argsort(1)[:, 4]
                assert np.array_equal(rec, ref[f"receiver{bank}"])
                base = ref[f"timing{bank}"]
                names = ["EE", "LL", "EL", "LE"]
            else:
                names = ["0", "1", "-1"]
                base = ref["confirm"][:, :96]
                rec = ref["confirm_order"][:96, 4]
            for i, name in enumerate(names):
                if bank < 0:
                    with np.load(root / f"trace{k}_{name}.npz") as z:
                        assert np.array_equal(z["mask"], masks.cpu().numpy())
                        assert np.array_equal(rec, z["order"][:, 4])
                        j = to_gpu(z["residual"])
                        w = (j[:, 0] + to_gpu(z["prediction"][:, 0])).mT.contiguous()
                        o = w.mT[:, None] - to_gpu(z["own"])
                        if name == "0":
                            torch.testing.assert_close(
                                bypass(m, w, masks),
                                to_gpu(z["own"]),
                                rtol=2e-5,
                                atol=2e-5,
                            )
                else:
                    w = to_gpu(cells[i])
                    outputs = [
                        m(w, h.expand(len(w), -1, -1), diagnose=True, loss=False)
                        for h in masks
                    ]
                    o, j = [
                        w.mT[:, None]
                        - torch.stack([v[key].flatten(-2) for v in outputs], 1)
                        for key in ["own", "reconstruction"]
                    ]
                np.testing.assert_allclose(
                    j[..., -1].abs().mean(1).cpu().numpy(),
                    base[i, :, 1],
                    atol=2e-5,
                    rtol=2e-5,
                )
                a2 = score(obs(o, w, masks), pars)[0][:, 5].cpu().numpy()
                e = endpoints(
                    o.cpu().numpy().astype(float), j.cpu().numpy().astype(float)
                )
                for level in ["local", "system"]:

                    def pool(v, mx=False):
                        if level == "local":
                            return v[np.arange(len(rec)), rec]
                        return v.max(1) if mx else v.mean(1)

                    a, b, c, d = pool(e).T
                    for t, vals in enumerate(
                        zip(
                            a,
                            b,
                            c,
                            d,
                            pool(np.sqrt(e[..., 0])),
                            pool(np.sqrt(e[..., 1])),
                            pool(a2, True),
                            pool(base[i, :, 5], True),
                        )
                    ):
                        rows.append(
                            dict(
                                model=cell,
                                lag=lag,
                                noise=sig,
                                bank=bank,
                                level=level,
                                case=name,
                                record=t,
                                **dict(
                                    zip(
                                        [
                                            "o2",
                                            "j2",
                                            "g8",
                                            "view_g",
                                            "own",
                                            "joint",
                                            "own_A2",
                                            "joint_A2",
                                        ],
                                        vals,
                                    )
                                ),
                            )
                        )
        print(cell, k, flush=True)
    df = pd.DataFrame(rows)
    df["gain"] = df.o2 - df.j2
    df.to_csv(DEST / f"records_{cell}.csv.gz", index=False)
    by = ["model", "lag", "noise", "bank", "level"]
    save(
        "cells_" + cell,
        df.groupby(by + ["case"])
        .mean(numeric_only=True)
        .reset_index()
        .drop(columns="record"),
    )
    summary = []
    for group, b in df.groupby(by):
        weak = group[3] == -1
        for task in ["both", "1", "-1"] if weak else ["balanced"]:
            a = b[b.case.isin(["0"] if weak else ["EE", "LL"])]
            z = b[
                b.case.isin(
                    ["1", "-1"]
                    if task == "both"
                    else (["EL", "LE"] if not weak else [task])
                )
            ]
            row = dict(zip(by, group))
            row.update(
                task=task,
                g0=a.gain.mean(),
                g1=z.gain.mean(),
                g80=a.g8.mean(),
                g81=z.g8.mean(),
            )
            for key in ["own", "joint", "own_A2", "joint_A2"]:
                metrics = compare(a[key].values, z[key].values, np.inf)
                for j in ["auc", "ap", "gap", "tpr5"]:
                    row[key + "_" + j] = metrics[j]
            summary.append(row)
    save("controlled_" + cell, summary)


def paths(o, j):
    return np.column_stack([abs(z).mean(1) for z in (o, j)])


def cuts(s):
    return np.sort(s, axis=0)[int(np.ceil(0.95 * (len(s) + 1))) - 1]


@torch.no_grad()
def probe():
    setup(2025)
    checks = []
    for arm in "BD":
        path = OUT / "real" / arm / "source" / "selected.pt"
        m, _ = load(path)
        assert (
            digest(path) == read(OUT / "normal" / (arm + "Z") / "checks.json")["model"]
        )
        x, ids = list(skblocks())[-1]
        ms = evaluation_masks(x.shape[-1], "cuda")
        scores = []
        for batch in np.array_split(ids, 16):
            w = gather(x, batch)
            outputs = [
                m(w, h.expand(len(w), -1, -1), diagnose=True, loss=False) for h in ms
            ]
            o, j = [
                torch.stack([v[key].flatten(-2) for v in outputs], 1)
                for key in ["own", "reconstruction"]
            ]
            sx = w[:, -1]
            scores.append(
                paths(*[(sx - z[..., -1].mean(1)).cpu().numpy() for z in [o, j]])
            )
        np.save(DEST / (arm + "_normal.npy"), np.concatenate(scores))
        # At positions visible to this view: same-view own sees self, stitched
        # own uses the opposite mask and can read values forbidden here.
        h = ms[0].expand(len(w), -1, -1)
        hidden = h.repeat_interleave(16, -1)

        def view(y, mask):
            return {
                k: v.flatten(-2) for k, v in m.view(y, mask, diagnose=True)[1].items()
            }

        a = view(w, h)
        b = view(w + hidden.mT * 3, h)
        c = view(w, ~h)
        d = view(w + hidden.mT * 3, ~h)
        assert torch.equal(a["own"], b["own"])
        # Perturb only a visible position once per row and channel.
        pos = (~hidden).long().argmax(-1, keepdim=True)
        change = torch.zeros_like(w.mT).scatter(-1, pos, 3)
        e = view(w + change.mT, h)

        def at(z):
            return z.gather(-1, pos).abs().max().item()

        checks.append(
            dict(
                arm=arm,
                sha=digest(path),
                same_view_hidden=(a["own"] - b["own"]).abs().max().item(),
                own_self=at(e["own"] - a["own"]),
                past_self=at(e["past"] - a["past"]),
                stitched_forbidden=at(d["own"] - c["own"]),
            )
        )
    save("isolation", checks)


def normal(path):
    with np.load(path) as data:
        # true value is common to both paths. Use the archived joint residual directly.
        v = data["values"][:, :, :, -1, :].astype(float)
        ends = data["index"]
    p, u, j, r = np.moveaxis(v, -1, 0)
    y = j + r
    o = r + (j - u)
    table = dict(
        n=len(v),
        zero2=(y * y).mean(),
        past2=((y - p) ** 2).mean(),
        own2=(o * o).mean(),
        joint2=(r * r).mean(),
        view_g=(o * o - r * r).mean(),
    )
    if ends.ndim != 1:
        return table, None, None
    assert (np.diff(ends) > 0).all()
    mid = (ends[-1] + 1) // 2
    left = ends < mid
    right = ends - 191 >= mid
    assert ends[right].min() - ends[left].max() >= 192
    o, r = o.mean(1), r.mean(1)
    g = o * o - r * r
    first, last = [g[idx].mean(0) for idx in (left, right)]
    table.update(
        early_n=left.sum(),
        late_n=right.sum(),
        last_early=ends[left].max(),
        first_late=ends[right].min(),
        early=first.mean(),
        late=last.mean(),
        rho=spearmanr(first, last).statistic,
        keep=((first > 0) & (last > 0)).sum(),
        positive=(first > 0).sum(),
        width=len(first),
        win_late=(last > 0).sum(),
        g=g.mean(),
        own_mse=(o**2).mean(),
        joint_mse=(r**2).mean(),
    )
    return table, cuts(paths(o, r)), (first, last)


def gain_summary(mask, err):
    a, b = err[mask].T
    if not len(a):
        return dict(n=0)
    delta = a - b
    return dict(
        n=len(a),
        own_mse=a.mean(),
        joint_mse=b.mean(),
        gain=delta.mean(),
        median=np.median(delta),
        positive=(delta > 0).mean(),
        skill=delta.sum() / a.sum() if a.sum() else np.nan,
    )


def rolling(key, y, clean, s, g):
    # time is absolute within a panel. Every score comes from a distinct W192 input.
    for left in range(0, len(y) - 2 * 512 - 191 + 1, 2 * (512 + 191)):
        prev = np.flatnonzero(clean[left : left + 512]) + left
        if len(prev) < 64:
            continue
        r = left + 512 + 191
        right = slice(r, r + 512)
        nxt = clean[right]
        delta = g[prev].mean(0)
        row = dict(
            **key,
            left=left,
            right=r,
            n_prior=len(prev),
            early=delta.mean(),
            n_normal=nxt.sum(),
            n_event=y[right].sum(),
            prior_fraction=(delta > 0).mean(),
        )
        if nxt.any():
            after = g[right][nxt].mean(0)
            row.update(
                late=after.mean(),
                rho=spearmanr(delta, after).statistic,
                retained=(after[delta > 0] > 0).mean() if (delta > 0).any() else np.nan,
            )
        if 0 < row["n_event"] < 512:
            row["event_gain"] = g[right][y[right]].mean()
            for name, fn in [("ap", average_precision_score), ("roc", roc_auc_score)]:
                row[name] = fn(y[right], s[right, 1]) - fn(y[right], s[right, 0])
        yield row


def real_unit(path):
    meta = read(path)
    tag = meta["cell"] + meta["stage"]
    task = path.stem
    sk = task.startswith("sk_")
    bank = path.with_suffix(".npz")
    assert digest(bank) == meta["sha"]
    root = OUT / "normal" / tag
    assert read(root / "checks.json")["model"] == meta["model"]
    metrics, groups, events, channels, blocks, panel = [], [], [], [], [], []
    outputs = metrics, groups, events, channels, blocks, panel
    if sk:
        segment = pd.read_csv(SK / "segments.csv").iloc[int(task[3:])]
        if not segment.ranked:
            return outputs
        assert (
            segment.file == meta["input"]
            and segment.start + 191 == meta["start"]
            and segment.stop == meta["stop"]
        )
        file = segment.file
        truth = pd.read_csv(RAW / file, sep=";").anomaly.to_numpy()
        domain = "SKAB"
        cut = cuts(np.load(DEST / (tag[0] + "_normal.npy")))
    else:
        domain = "SMD" if task.startswith("machine") else task
        file = task
        norm, cut, history = normal(root / (task + ".npz"))
        panel.append(dict(tag=tag, task=task, domain=domain, **norm))
        truth = labels(task)
    with np.load(bank) as z:
        j = z["residual"].astype(float)
        o = j + (z["prediction"].astype(float) - z["own"])
        official = z["scores"][:, 0]
    assert len(j) == meta["stop"] - meta["start"]
    clean = np.zeros(len(truth), dtype=bool)
    counts = np.r_[0, np.cumsum(np.asarray(truth) > 0)]
    clean[191:] = counts[192:] == counts[:-192]
    for name, (a, b) in meta["panels"].items():
        key = dict(tag=tag, domain=domain, task=task, file=file, panel=name, origin=a)
        ix = slice(a - meta["start"], b - meta["start"])
        y = np.asarray(truth[a:b]) > 0
        nx = clean[a:b]
        assert not (nx & y).any()
        s = paths(o[ix], j[ix])
        g = o[ix] ** 2 - j[ix] ** 2
        err = np.column_stack([(v[ix] ** 2).mean(1) for v in (o, j)])
        names = ["own", "joint"]
        met, ev, _ = assess(y, a, dict(zip(names, s.T)), dict(zip(names, cut)), key)
        metrics.extend(met)
        subsets = dict(normal=~y, clean=nx, event=y)
        for i, p in enumerate(names):
            subsets["high_" + p] = (~y) & (s[:, i] > cut[i])
            subsets["clean_high_" + p] = nx & (s[:, i] > cut[i])
            subsets["miss_" + p] = np.zeros_like(y)
        for left, right in zip(ev[: len(ev) // 2], ev[len(ev) // 2 :]):
            assert (
                left["start"] == right["start"]
                and left["method"] == "own"
                and right["method"] == "joint"
            )
            sel = slice(left["start"] - a, left["end"] - a)
            for r in (left, right):
                if r["hit"] == 0:
                    subsets["miss_" + r["method"]][sel] = True
            events.append(
                dict(
                    **key,
                    start=left["start"],
                    end=left["end"],
                    rank0=left["rank"],
                    rank1=right["rank"],
                    dr=right["rank"] - left["rank"],
                    hit0=left["hit"],
                    hit1=right["hit"],
                    **gain_summary(sel, err),
                )
            )
        for group, mask in subsets.items():
            groups.append(dict(**key, group=group, **gain_summary(mask, err)))
        if not sk:
            for c, (early, late) in enumerate(zip(*history)):
                row = dict(
                    **key,
                    channel=c,
                    early=early,
                    late=late,
                    normal=g[~y, c].mean(),
                    event=g[y, c].mean(),
                )
                for v, p in zip((o, j), names):
                    q = abs(v[ix, c])
                    row[p + "_roc"] = roc_auc_score(y, q)
                    row[p + "_ap"] = average_precision_score(y, q)
                channels.append(row)
            blocks.extend(rolling(key, y, nx, s, g))
        if task == "PSM" and name == "query":
            np.savez_compressed(
                DEST / (tag + ".npz"),
                t=np.arange(a, b),
                y=y,
                s=s,
                gain=g.mean(1),
                official=official[ix],
            )
    return outputs


def real():
    jobs = sorted(
        p
        for p in (OUT / "banks").glob("*/*/*.json")
        if p.parent.parent.name + p.parent.name in {"BZ", "DZ", "DS", "DU"}
    )
    assert len(jobs) == 136
    with ProcessPoolExecutor(8) as executor:
        results = list(executor.map(real_unit, jobs))
    for name, data in zip(
        ["metrics", "gains", "events", "channels", "blocks", "normal"], zip(*results)
    ):
        flat = [row for unit in data for row in unit]
        if name == "normal":
            for tag in ("BZ", "DZ"):
                for task in ("TEP", "HAI"):
                    flat.append(
                        dict(
                            tag=tag,
                            domain=task,
                            task=task,
                            **normal(OUT / "normal" / tag / (task + ".npz"))[0],
                        )
                    )
        save(name, flat)


def ranked(path):
    # Descriptive rank decomposition. Change normals and event scores in
    # either order, average marginal effects. No labels in model inference.
    meta = read(path)
    task = path.stem
    if task.startswith("sk_"):
        seg = pd.read_csv(SK / "segments.csv").iloc[int(task[3:])]
        if not seg.ranked:
            return []
        truth = pd.read_csv(RAW / seg.file, sep=";").anomaly.values
    else:
        truth = labels(task)
    with np.load(path.with_suffix(".npz")) as z:
        j = z["residual"].astype(float)
        o = j + (z["prediction"].astype(float) - z["own"])
    out = []
    for name, (a, b) in meta["panels"].items():
        y = np.asarray(truth[a:b]) > 0
        ix = slice(a - meta["start"], b - meta["start"])
        s = paths(o[ix], j[ix])

        def rank(i, k):
            ref = np.sort(s[~y, k])
            return (
                np.searchsorted(ref, s[:, i], "left")
                + np.searchsorted(ref, s[:, i], "right")
            ) / (2 * len(ref))

        aa, ab, ba, bb = rank(0, 0), rank(0, 1), rank(1, 0), rank(1, 1)
        normal = ((ab - aa) + (bb - ba)) / 2
        event = ((ba - aa) + (bb - ab)) / 2
        np.testing.assert_allclose(normal + event, bb - aa, atol=1e-12)
        d = np.diff(np.r_[0, y, 0])
        for lft, rgt in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            seg = slice(lft, rgt)
            out.append(
                dict(
                    tag=meta["cell"] + meta["stage"],
                    task=task,
                    panel=name,
                    start=lft + a,
                    end=rgt + a,
                    normal_rank=normal[seg].mean(),
                    event_rank=event[seg].mean(),
                    own_level=s[seg, 0].mean(),
                    joint_level=s[seg, 1].mean(),
                    normal_shift=(s[~y, 1] - s[~y, 0]).mean(),
                )
            )
    return out


def rank_effect():
    jobs = sorted(
        p
        for p in (OUT / "banks").glob("*/*/*.json")
        if p.parent.parent.name + p.parent.name in {"BZ", "DZ", "DS", "DU"}
    )
    with ProcessPoolExecutor(6) as executor:
        save("rank", [r for unit in executor.map(ranked, jobs) for r in unit])


@torch.no_grad()
def prefix():
    # Stored prior is from the hidden view. Rebuild the VISIBLE-view p for
    # the statistics prefix and check its complement against the archive.
    setup(2025)
    rows = []
    for tag in ("BZ", "DZ", "DS", "DU"):
        root = OUT / "normal" / tag
        stage = dict(Z="source", S="S", U="U_PSM")[tag[1]]
        path = (
            OUT
            / "real"
            / tag[0]
            / stage
            / ("selected.pt" if tag[1] == "Z" else "final.pt")
        )
        assert digest(path) == read(root / "checks.json")["model"]
        m, _ = load(path)
        for file in sorted(root.glob("*.npz")):
            z = np.load(file)["values"]
            masks = evaluation_masks(z.shape[2], "cuda").repeat_interleave(16, -1)
            total = torch.zeros(4, device="cuda", dtype=torch.float64)
            diff = 0.0
            for v in torch.as_tensor(z, device="cuda").split(32):
                x = v[:, 0, ..., 2] + v[:, 0, ..., 3]
                for h, old in zip(masks, v.unbind(1)):
                    h = h.expand_as(x)
                    u = m.read.history(x * (~h), ~h)
                    w = m.read.history(x * h, h)
                    diff = max(
                        diff, (torch.where(h, u, w) - old[..., 0]).abs().max().item()
                    )
                    y = x[..., :160]
                    p = torch.where(h, w, u)[..., :160]
                    total += torch.stack(
                        [
                            y.square().double().sum(),
                            (y - p).square().double().sum(),
                            y.double().sum(),
                            torch.ones_like(y).double().sum(),
                        ]
                    )
            assert diff < 2e-5
            base, risk, _, n = total.cpu().numpy()
            rows.append(
                dict(
                    tag=tag,
                    task=file.stem,
                    n=int(n),
                    zero_rmse=np.sqrt(base / n),
                    past_rmse=np.sqrt(risk / n),
                    skill=1 - risk / base,
                    hidden_error=diff,
                )
            )
    save("prefix", rows)


def official_unit(path):
    # Recover the historical official definitions, independently of diagnostic cutoffs.
    meta = read(path)
    task = path.stem
    if task.startswith("sk_"):
        seg = pd.read_csv(SK / "segments.csv").iloc[int(task[3:])]
        if not seg.ranked:
            return [], []
        truth = pd.read_csv(RAW / seg.file, sep=";").anomaly.values
    else:
        truth = labels(task)
    with np.load(path.with_suffix(".npz")) as z:
        j = z["residual"].astype(float)
        o = j + (z["prediction"].astype(float) - z["own"])
        official = z["scores"][:, 0]
    cut = meta["cut"][0]
    out, ev = [], []
    for name, (a, b) in meta["panels"].items():
        key = dict(tag=meta["cell"] + meta["stage"], task=task, panel=name)
        y = np.asarray(truth[a:b]) > 0
        ix = slice(a - meta["start"], b - meta["start"])
        err = np.column_stack([(v[ix] ** 2).mean(1) for v in (o, j)])
        hit = official[ix] > cut
        miss = np.zeros_like(hit)
        d = np.diff(np.r_[0, y, 0])
        for i, t in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            miss[i:t] = not hit[i:t].any()
            ev.append(dict(**key, start=a + i, end=a + t, official_hit=hit[i:t].mean()))
        for label, mask in [("official_high", (hit & ~y)), ("official_miss", miss)]:
            out.append(dict(**key, group=label, cut=cut, **gain_summary(mask, err)))
    return out, ev


def audit():
    jobs = sorted(
        p
        for p in (OUT / "banks").glob("*/*/*.json")
        if p.parent.parent.name + p.parent.name in {"BZ", "DZ", "DS", "DU"}
    )
    with ProcessPoolExecutor(6) as executor:
        units = list(executor.map(official_unit, jobs))
    save("official_groups", [r for pair in units for r in pair[0]])
    ev = pd.DataFrame([r for pair in units for r in pair[1]])
    old = pd.read_csv(OUT / "tables" / "events.csv.gz")
    old["tag"] = old.method + old.stage
    old = old[(old["read"] == "official") & old.tag.isin(["BZ", "DZ", "DS", "DU"])]
    keys = ["tag", "task", "panel", "start", "end"]
    joined = ev.merge(old[keys + ["hit", "rank"]], on=keys, validate="1:1")
    assert len(joined) == len(ev) == len(old)
    np.testing.assert_allclose(joined.official_hit, joined.hit, atol=1e-12)
    save(
        "official_events",
        joined.drop(columns="hit").rename(columns={"rank": "official_rank"}),
    )
    checks = []
    for c in "BD":
        root = OUT / "mechanism" / (c + "2025")
        for k in range(6):
            with np.load(root / f"trace{k}_0.npz") as b:
                ix = np.arange(len(b["order"]))
                j = b["order"][:, 4]
                for sign in [1, -1]:
                    with np.load(root / f"trace{k}_{sign}.npz") as r:
                        for path in ["own", "prediction"]:
                            change = abs(
                                r[path][ix, :, j, -8:] - b[path][ix, :, j, -8:]
                            ).max()
                            checks.append(
                                dict(
                                    model=c,
                                    layer=k,
                                    sign=sign,
                                    path=path,
                                    max_change=change,
                                )
                            )
    save("edit_check", checks)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    if sys.argv[1] == "synthetic":
        synthetic(sys.argv[2])
    elif sys.argv[1] == "probe":
        probe()
    elif sys.argv[1] == "real":
        real()
    elif sys.argv[1] == "rank":
        rank_effect()
    elif sys.argv[1] == "prefix":
        prefix()
    elif sys.argv[1] == "audit":
        audit()
    else:
        raise ValueError(sys.argv[1])
