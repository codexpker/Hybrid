"""Post-sealing ranking attribution. Labels never enter conditional prediction."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from .measure import labels
from .operating_state import parent, output_root, SEEDS
from .train import ROOT, digest

OUT = Path("results/receiver_response_gap")
PARENT = "increment_full"


@torch.no_grad()
def effects(model, x, scale):
    mu, b, base, h, *_ = model.parts(x)
    p = base * (-h).exp()[..., None, None]
    r = x[:, 64:].mT - b
    delta = mu - b

    def dot(u, v):
        return (u[..., None, :] @ p @ v[..., None])[..., 0, 0]

    qb = dot(r, r)
    q = dot(r - delta, r - delta)
    cross = -2 * dot(r, delta)
    norm = dot(delta, delta)
    err = ((q - qb - cross - norm).abs() / (1 + q + qb + norm)).amax()
    assert err < 1e-4
    old = (qb / 8).log1p() / scale
    new = (q / 8).log1p() / scale
    k = math.ceil(math.sqrt(x.shape[-1]))
    va, ia = old.topk(k)
    vb, ib = new.topk(k)
    fixed = new.gather(-1, ia).mean(-1)
    entries = (ia[..., None] == ib[..., None, :]).any(-1).float().mean(-1)
    cols = dict(
        base=va.mean(-1),
        full=vb.mean(-1),
        fixed=fixed,
        local_base=old.mean(-1),
        local_full=new.mean(-1),
        cross=cross.mean(-1),
        delta_norm=norm.mean(-1),
        delta_q=(q - qb).mean(-1),
        mse_change=((r - delta).square() - r.square()).mean((-2, -1)),
        turn=1 - entries,
        competition=vb.mean(-1) - fixed,
    )
    return {k: v.cpu().numpy() for k, v in cols.items()}


def summarize(frame, y, lo, all_labels, task, seed, panel, mode):
    a = frame.copy()
    for k in ("base", "full", "fixed", "local_base", "local_full"):
        a["rank_" + k] = rankdata(a[k]) / len(a)
    a["rank_change"] = a.rank_full - a.rank_base
    a["rank_down"] = (a.rank_change < 0).astype(float)
    a["fixed_rank_change"] = a.rank_fixed - a.rank_base
    a["all_mean_rank_change"] = a.rank_local_full - a.rank_local_base
    a["normal_exceed_base"] = (a.base >= a.loc[~y, "base"].quantile(0.99)).astype(float)
    a["normal_exceed_full"] = (a.full >= a.loc[~y, "full"].quantile(0.99)).astype(float)
    bounds = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
    rows = []

    def collect(g, kind, i, j, complete):
        if g.empty:
            return
        values = g.mean(numeric_only=True).to_dict()
        values.update(
            dict(
                task=task,
                seed=seed,
                panel=panel,
                mode=mode,
                group=kind,
                start=i,
                stop=j,
                n=len(g),
                complete=complete,
                p99_base=g.base.quantile(0.99),
                p99_full=g.full.quantile(0.99),
                rank_change_median=g.rank_change.median(),
                normal_tail_shift=g.full.quantile(0.99) - g.base.quantile(0.99),
            )
        )
        rows.append(values)

    collect(a[~y], "normal_points", lo, lo + len(y), None)
    collect(a[y], "event_points", lo, lo + len(y), None)
    collect(
        a[(~y) & (a.base >= a.loc[~y, "base"].quantile(0.99))],
        "base_normal_tail",
        lo,
        lo + len(y),
        None,
    )
    for i, j in zip(bounds[:-1], bounds[1:]):
        complete = (lo + i == 0 or all_labels[lo + i - 1] != y[i]) and (
            lo + j == len(all_labels) or all_labels[lo + j] != y[i]
        )
        collect(
            a.iloc[i:j],
            "event" if y[i] else "normal_segment",
            lo + i,
            lo + j,
            bool(complete),
        )
    for row in rows[:2]:
        for key in ("base", "full", "fixed", "local_base", "local_full"):
            row["AP_" + key] = average_precision_score(y, a[key]) if y.any() else np.nan
    return rows


def run(task, seed, *, refresh=False):
    out = OUT / "attribution" / f"{task.name}_{seed}.csv"
    if out.exists() and not refresh:
        return
    ident = json.loads((task / "identity.json").read_text())
    bankdir = output_root(PARENT) / "banks" / task.name / f"{PARENT}_{seed}_source"
    receipt = json.loads((bankdir / "receipt.json").read_text())
    model, sha = parent(PARENT, seed)
    assert (
        sha == receipt["parent"] and digest(bankdir / "scores.npz") == receipt["bank"]
    )
    data = torch.from_numpy(np.load(task / "numeric.npy")).cuda()
    lo, hi = ident["panels"]["public"]
    idx = torch.arange(-71, 1, device="cuda")
    blocks = []
    for i in range(lo, hi, 256):
        win = data[
            torch.arange(i, min(i + 256, hi), device="cuda")[:, None]
            - ident["origin"]
            + idx
        ]
        blocks.append(pd.DataFrame(effects(model, win, receipt["scale"])))
    frame = pd.concat(blocks, ignore_index=True)
    lab = np.asarray(labels(task.name), dtype=bool)
    with np.load(bankdir / "scores.npz") as s:
        for col, key in [("base", "no_peer_response_public"), ("full", "Z_public")]:
            error = np.abs(frame[col] - s[key]) / (1 + np.abs(s[key]))
            frame[col + "_bank_error"] = error
            assert np.isfinite(error).all() and np.quantile(error, 0.999) < 0.001, (
                task,
                seed,
                col,
                error.describe(),
            )
            # Rank the exact archived scalar. Local quadratic terms use the direct physical forward.
            frame[col] = s[key]
        rows = summarize(frame, lab[lo:hi], lo, lab, task.name, seed, "public", "Z")
        q, v = ident["panels"]["query"]
        if ident["eligible"]:
            for mode, prior in [("normal_support", "Z"), ("F", "normal_support")]:
                scores = pd.DataFrame(
                    {"base": s[prior + "_query"], "full": s[mode + "_query"]}
                )
                # Support contrasts have only the sealed system scores.
                for col in ("base", "full"):
                    scores["rank_" + col] = rankdata(scores[col]) / len(scores)
                scores["rank_change"] = scores.rank_full - scores.rank_base
                y = lab[q:v]
                cuts = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
                for i, j in zip(cuts[:-1], cuts[1:]):
                    g = scores.iloc[i:j]
                    rows.append(
                        dict(
                            task=task.name,
                            seed=seed,
                            panel="query",
                            mode=mode + " minus " + prior,
                            group="event" if y[i] else "normal_segment",
                            start=q + i,
                            stop=q + j,
                            n=j - i,
                            complete=(q + i == 0 or lab[q + i - 1] != y[i])
                            and (q + j == len(lab) or lab[q + j] != y[i]),
                            rank_change=g.rank_change.mean(),
                            rank_down=(g.rank_change < 0).mean(),
                            base=g.base.mean(),
                            full=g.full.mean(),
                        )
                    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(out)
    print(task.name, seed, flush=True)


def support_context():
    rows = []
    for task in sorted((ROOT / "inputs").iterdir()):
        ident = json.loads((task / "identity.json").read_text())
        if not ident["eligible"]:
            continue
        low, high = ident["panels"]["query"]
        lab = np.asarray(labels(task.name), dtype=bool)
        y = lab[low:high]
        cuts = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
        for seed in SEEDS:
            file = (
                output_root(PARENT)
                / "banks"
                / task.name
                / f"{PARENT}_{seed}_source"
                / "scores.npz"
            )
            with np.load(file) as s:
                for old, new in [("Z", "normal_support"), ("normal_support", "F")]:
                    before = rankdata(s[old + "_query"]) / len(y)
                    after = rankdata(s[new + "_query"]) / len(y)
                    for i, j in zip(cuts[:-1], cuts[1:]):
                        full = (low + i == 0 or lab[low + i - 1] != y[i]) and (
                            low + j == len(lab) or lab[low + j] != y[i]
                        )
                        prior = before[i:j].mean()
                        rows.append(
                            dict(
                                task=task.name,
                                seed=seed,
                                contrast=new + " minus " + old,
                                event=int(y[i]),
                                complete=full,
                                start=low + i,
                                stop=low + j,
                                prior_mean_rank=prior,
                                upper_quartile=prior >= 0.75,
                                new_mean_rank=after[i:j].mean(),
                                change=(after[i:j] - before[i:j]).mean(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "support_rank_context.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "support":
        support_context()
        sys.exit(0)
    shard = int(sys.argv[1])
    jobs = [
        (task, seed) for task in sorted((ROOT / "inputs").iterdir()) for seed in SEEDS
    ]
    for task, seed in jobs[shard::4]:
        run(task, seed)
