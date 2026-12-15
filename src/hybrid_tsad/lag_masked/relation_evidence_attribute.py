"""Post-hoc attribution only. No fitted, selected or deployed outputs."""

import sys
import torch
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from . import guided_synthetic as g, correspondence_evaluate as ev
from .generic_structure import get
from .relation_evidence import SEEDS, OUT, feature, LAGS
from .innovation_real import entries
from .relation_evidence_train import branch


def agree(ids):
    i, j = np.triu_indices(5, 1)
    return (ids[:, i] == ids[:, j]).mean()


@torch.no_grad()
def timing(seed):
    m, _ = get("real", "Time", seed, "G")
    masks = g.evaluation_masks(8, "cuda")
    cfg = ev.read(OUT / f"{seed}_S.json")
    rows = []
    g.timing.BANKS = (*g.timing.BANKS, ("confirm", 2026135000, 2026136000))
    g.timing.CLEAN = (*g.timing.CLEAN, 2026137000)
    for k, (lag, sigma) in enumerate(g.STRATA):
        data = np.load(OUT / "mechanism" / f"controlled{seed}_{k}.npz")
        for bank in range(3):
            cells, perm, *_ = g.timing.inputs(bank, lag, sigma)
            order = perm.argsort(1)
            r = order[:, 4]
            true = order[:, 0] * 7 + LAGS.index(lag)
            i = np.arange(len(r))
            for ci, x in enumerate(cells[:4]):
                batch = torch.tensor(x, device="cuda")
                trace = {}
                f = feature(batch, trace=trace).cpu().numpy()
                ids = trace["candidate"].cpu().numpy()[i, :, r]
                views = trace["views"].cpu().numpy()[i, :, r]
                avail = []
                sel = []
                G = []
                for h in masks:
                    v = torch.where(h[r, -1][:, None, None], h, ~h)
                    pred, info = m.view(batch, v, details=True, diagnose=True)
                    a = info["attention"][i, -1, :, r].mean(1)
                    avail.append(info["legal"][i, -1, 0, r, true].cpu().numpy())
                    sel.append(a.argmax(-1).cpu().numpy())
                    y = batch[i, -1, r]
                    G.append(
                        (
                            (info["own"][i, r, -1, -1] - y).square()
                            - (pred[i, r, -1, -1] - y).square()
                        )
                        .cpu()
                        .numpy()
                    )
                top = np.stack(sel, 1)
                legal = np.stack(avail, 1)
                q = data["timing" + str(bank)][ci]
                assert np.allclose(branch(f, cfg), q[:, 3, 1], atol=1e-5)
                for stage, h, idx in [
                    ("Uniform", dict(cfg, weights=[0.25] * 4), 5),
                    ("S", cfg, 4),
                ]:
                    rel = branch(views, h)
                    assert np.allclose(
                        cfg["k"] * rel.mean(1), q[:, idx, 0] - q[:, 0, 0], atol=1.0e-4
                    )
                    ranks = rankdata(rel, axis=0)
                    rows.append(
                        dict(
                            seed=seed,
                            bank=bank,
                            lag=lag,
                            noise=sigma,
                            cell=g.timing.CELLS[ci],
                            stage=stage,
                            legal_true=legal.sum(),
                            all_true=legal.size,
                            stat_correct=((ids == true[:, None]) & legal).sum(),
                            neural_correct=((top == true[:, None]) & legal).sum(),
                            stat_exact=(ids == true[:, None]).mean(),
                            stat_lag=(ids % 7 == true[:, None] % 7).mean(),
                            neural_exact=(top == true[:, None]).mean(),
                            neural_lag=(top % 7 == true[:, None] % 7).mean(),
                            stat_view_agree=agree(ids),
                            neural_view_agree=agree(top),
                            stat_neural_agree=(ids == top).mean(),
                            joint_gain=np.mean(G),
                            view_rank_sd=(ranks / len(r)).std(1).mean(),
                            view_cv=rel.std(1).mean() / max(rel.mean(), 1e-10),
                            local_relation=rel.mean(),
                            system_relation=branch(f, h).mean(),
                            local=q[:, idx, 0].mean(),
                            system=q[:, idx, 1].mean(),
                            time=q[:, 0, 1].mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / f"views{seed}.csv", index=False)


def real():
    rows = []
    drift = []
    for task, get_batch, panels, _ in entries("Z"):
        if task.startswith("sk_"):
            row = pd.read_csv(ev.SK / "segments.csv").iloc[int(task[3:])]
            if not row.ranked:
                continue
            file = row.file
            labels = pd.read_csv(ev.RAW / file, sep=";").anomaly.to_numpy()
            domain = "SKAB"
        else:
            labels = ev.labels(task)
            file = task
            domain = "SMD" if task.startswith("machine") else task
        cs = np.r_[0, (labels > 0).cumsum()]
        for panel, (a, b) in panels.items():
            first = OUT / f"score_{panel}_{task}_2025.npz"
            if not first.exists():
                continue
            idx = np.arange(a, b)
            clean = (cs[idx + 1] - cs[idx - 191]) == 0
            # Descriptive co-movement, using only the already observed 192 samples.
            parts = []
            for lo in range(a, b, 1024):
                x = get_batch(np.arange(lo, min(lo + 1024, b)))
                delta = (x[:, -16:].mean(1) - x[:, -32:-16].mean(1)).abs()
                parts.append(
                    (delta > x[:, :160].std(1, unbiased=False).clamp_min(0.05))
                    .float()
                    .mean(1)
                    .cpu()
                    .numpy()
                )
            many = np.concatenate(parts) >= 0.25
            for seed in SEEDS:
                f = np.load(OUT / f"score_{panel}_{task}_{seed}.npz")
                if panel == "query":
                    for group, p in [
                        ("all", idx >= 0),
                        ("normal", clean),
                        ("event", labels[idx] > 0),
                    ]:
                        if not p.any():
                            continue
                        x = f["E-S"][p]
                        y = f["E-U"][p]
                        drift.append(
                            dict(
                                task=task,
                                domain=domain,
                                seed=seed,
                                group=group,
                                n=p.sum(),
                                mean_shift=(y - x).mean(),
                                max_abs=abs(y - x).max(),
                                mean_abs=abs(y - x).mean(),
                                rank_abs=np.mean(abs(rankdata(x) - rankdata(y)))
                                / len(x),
                            )
                        )
                for method in ["Time", "E-S", "Uniform", "Relation"]:
                    v = f[method]
                    cfg = ev.read(OUT / f"{seed}_S.json")
                    cut = cfg["thresholds"][
                        {
                            "E-S": "combined",
                            "Time": "base",
                            "Relation": "relation",
                            "Uniform": "uniform",
                        }[method]
                    ]
                    rank = rankdata(v[clean]) / max(clean.sum(), 1)
                    for group, sel in [
                        ("cochange", many[clean]),
                        ("other", ~many[clean]),
                    ]:
                        if sel.any():
                            rows.append(
                                dict(
                                    domain=domain,
                                    file=file,
                                    task=task,
                                    seed=seed,
                                    panel=panel,
                                    group=group,
                                    method=method,
                                    n=sel.sum(),
                                    rank=rank[sel].mean(),
                                    top5=(rank[sel] > 0.95).mean(),
                                    fpr=(v[clean][sel] > cut).mean(),
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "coord.csv", index=False)
    pd.DataFrame(drift).to_csv(OUT / "drift.csv", index=False)


def decomposition():
    rows = []
    for path in sorted(OUT.glob("score_*.npz")):
        task = "_".join(path.stem.split("_")[2:-1])
        panel = path.stem.split("_")[1]
        seed = int(path.stem[-4:])
        meta = ev.read(path.with_suffix(".json"))
        a, b = meta["start"], meta["stop"]
        if task.startswith("sk_"):
            file = pd.read_csv(ev.SK / "segments.csv").iloc[int(task[3:])].file
            y = pd.read_csv(ev.RAW / file, sep=";").anomaly.to_numpy()
            domain = "SKAB"
        else:
            file = task
            domain = "SMD" if task.startswith("machine") else task
            y = ev.labels(task)
        pos = y[a:b] > 0
        with np.load(path) as f:
            t = f["Time"]
            r = f["E-S"] - t

            def gap(v):
                return v[pos].mean() - v[~pos].mean()

            def iqr(v):
                return np.diff(np.quantile(v[~pos], [0.25, 0.75]))[0]

            def precision(v):
                return pos[np.argsort(-v, kind="stable")[: int(pos.sum())]].mean()

            rows.append(
                dict(
                    domain=domain,
                    panel=panel,
                    seed=seed,
                    task=task,
                    file=file,
                    normal_T_iqr=iqr(t),
                    normal_R_iqr=iqr(r),
                    gap_T=gap(t),
                    gap_R=gap(r),
                    gap_total=gap(t + r),
                    p_at_count_T=precision(t),
                    p_at_count_total=precision(t + r),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "composition.csv", index=False)


if __name__ == "__main__":
    lane = int(sys.argv[1])
    if lane == 4:
        decomposition()
    elif lane == 3:
        real()
    else:
        timing(SEEDS[lane])
