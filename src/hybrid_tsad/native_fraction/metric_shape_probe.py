"""Fixed development-bank attribution and normal diagnostics with comparable log densities."""

import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .metric_shape import OUT, load, quantities, CUT, FEATURES
from .anchored_probe import records
from .anchored_cross import normals, packed
from .anchored_validate import holdout
from .reference_score import local, pool
from .train import write


def views(qs, refs, ls):
    for name, ref in refs.items():
        k = name.removesuffix("_direct")
        yield name, k, local(packed(qs[k], ls), ref)


@torch.no_grad()
def probe():
    rows = []
    comparisons = []
    for seed in (2025, 2026, 2027):
        m, cfg = load(seed, "fresh")
        for lag in (4, 8, 16):
            for noise in (0.04, 0.4):
                bank = {}
                for view in ("clean", "propagated", "delay", "weak"):
                    w, ids = records(680001, 96, lag, noise, view)
                    ls, r, a, vold, qs, vs, _, _ = quantities(w, m, cfg)
                    ix = np.arange(len(w))
                    rc = ids[:, 4].cpu().numpy()
                    for name, k, e in views(qs, cfg["refs"], ls):
                        order = np.argsort(-e, kind="stable", axis=-1)
                        rank = (order == rc[:, None]).argmax(-1) + 1
                        top = int(np.ceil(np.sqrt(e.shape[1])))
                        loc = e[ix, rc]
                        selected = rank <= top
                        system = pool(e)
                        self_contrib = loc * selected / top
                        bank[name, view] = (loc, system)
                        rows.append(
                            pd.DataFrame(
                                dict(
                                    seed=seed,
                                    lag=lag,
                                    noise=noise,
                                    view=view,
                                    record=680001 + ix,
                                    model=name,
                                    rank=rank,
                                    local=loc,
                                    in_top=selected,
                                    contribution=self_contrib,
                                    other=system - self_contrib,
                                    system=system,
                                )
                            )
                        )
                for name in cfg["refs"]:
                    for pos, neg in [
                        ("delay", "propagated"),
                        ("delay", "clean"),
                        ("weak", "clean"),
                        ("propagated", "clean"),
                    ]:
                        for readout, p, n in zip(
                            ("local", "system"), bank[name, pos], bank[name, neg]
                        ):
                            comparisons.append(
                                dict(
                                    seed=seed,
                                    lag=lag,
                                    noise=noise,
                                    model=name,
                                    contrast=pos + "-" + neg,
                                    readout=readout,
                                    auc=roc_auc_score(
                                        np.repeat([1, 0], len(n)), np.r_[p, n]
                                    ),
                                )
                            )
    trace = pd.concat(rows, ignore_index=True)
    trace.to_csv(OUT / "probe_trace.csv.gz", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "probe_auc.csv", index=False)


@torch.no_grad()
def normal():
    tails = []
    raw = []
    clipping = []
    for seed in (2025, 2026, 2027):
        m, cfg = load(seed, "fresh")
        f = cfg["fits"]["I_keep"]
        for name, x in list(normals()) + [
            (f"holdout-{domain}-{j}", x) for domain, j, _, x in holdout()
        ]:
            ls, r, a, vold, qs, vs, details, z = quantities(x, m, cfg)
            base, s, phi, d, lim, center, clipped = details
            zstd = (z.cpu().numpy() - np.array(f["center"])) / np.array(f["spread"])
            high = zstd[..., CUT] >= 2
            for i, feat in enumerate(FEATURES):
                clipping.append(
                    dict(
                        record=name,
                        seed=seed,
                        feature=feat,
                        present=high.size,
                        clipped=int((np.abs(zstd[..., i]) > 6).sum()),
                    )
                )
            pre = (base.mean(-1) + s[..., 0] * center[..., 0]).cpu().numpy()
            post = (base.mean(-1) + s[..., 0] * clipped[..., 0]).cpu().numpy()
            dc = r.mean(-1)
            centered = (r - dc[..., None]).square().sum(-1)
            # Include all high-projection positions, plus the same first window as a fixed contrast.
            sample = high.copy()
            sample[0] = True
            b, c = np.where(sample)
            raw.append(
                pd.DataFrame(
                    dict(
                        record=name,
                        seed=seed,
                        window=b,
                        receiver=c,
                        high=high[b, c],
                        projection_z=zstd[b, c, CUT],
                        mean_before=pre[b, c],
                        mean_after=post[b, c],
                        residual_mean=dc.cpu().numpy()[b, c],
                        demeaned_ss=centered.cpu().numpy()[b, c],
                        old_variance=vold.cpu().numpy()[b, c],
                        **{
                            k + "_variance": v.cpu().numpy()[b, c]
                            for k, v in vs.items()
                        },
                        **{
                            k + "_ratio_to_Ikeep": (v / vs["I_keep"])
                            .cpu()
                            .numpy()[b, c]
                            for k, v in vs.items()
                        },
                    )
                )
            )
            sign, logdet = torch.linalg.slogdet(a.double())
            assert (sign > 0).all()
            ls0 = ls.cpu().numpy()
            for model, k, e in views(qs, cfg["refs"], ls):
                ref = cfg["refs"][model]
                q = qs[k].double()
                lnvar = vs[k].double().log()
                nll = 0.5 * (
                    np.log(2 * np.pi)
                    + q / 8
                    + lnvar
                    - (logdet / 8 if k.startswith("A_") else 0)
                )
                for group, mask in [
                    ("all", np.ones_like(high)),
                    ("low_history_scale", ls0 < ref["cuts"][0]),
                    ("high_projection", high),
                ]:
                    if not mask.any():
                        continue
                    for statistic, arr in [
                        ("physical_variance", vs[k].cpu().numpy()),
                        ("energy", q.cpu().numpy()),
                        ("local", e),
                        ("physical_nll", nll.cpu().numpy()),
                    ]:
                        v = arr[mask]
                        quant = np.quantile(v, [0.5, 0.95, 0.99])
                        tails.append(
                            (
                                name,
                                seed,
                                model,
                                group,
                                statistic,
                                len(v),
                                v.mean(),
                                *quant,
                                v.max(),
                            )
                        )
                v = pool(e)
                tails.append(
                    (
                        name,
                        seed,
                        model,
                        "all",
                        "system",
                        len(v),
                        v.mean(),
                        *np.quantile(v, [0.5, 0.95, 0.99]),
                        v.max(),
                    )
                )
    pd.DataFrame(
        tails,
        columns="record seed model group statistic count mean median p95 p99 maximum".split(),
    ).to_csv(OUT / "normal_tails.csv.gz", index=False)
    projection_rows = pd.concat(raw, ignore_index=True)
    projection_rows.to_csv(OUT / "projection_rows.csv.gz", index=False)
    cols = ["mean_before", "mean_after", "residual_mean", "demeaned_ss"]
    cols.extend(c for c in projection_rows if c.endswith(("variance", "Ikeep")))
    summary = (
        projection_rows.loc[projection_rows.high]
        .groupby(["record", "seed"])[cols]
        .quantile([0.05, 0.5, 0.95, 0.99])
    )
    summary.index.names = ["record", "seed", "quantile"]
    summary.to_csv(OUT / "high_projection_summary.csv")
    pd.DataFrame(clipping).to_csv(OUT / "clipping.csv", index=False)


if __name__ == "__main__":
    t = time.monotonic()
    probe()
    normal()
    write(OUT / "probe_cost.json", {"seconds": time.monotonic() - t})
