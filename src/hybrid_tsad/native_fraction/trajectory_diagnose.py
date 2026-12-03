"""Sealed diagnostic panels for joint receiver conditioning and history translation."""

import math
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from time import sleep
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .trajectory_gap import OUT, receiver
from .joint_trajectory import SEEDS, conditional, relation, score
from .joint_eval import parent
from .anchored_probe import records
from .anchored_cross import normals
from .operating_adapt import calibration, score as receiver_score
from .revision_metrics import measure
from .measure import labels


def moments(x, net, rc):
    law = net.law(x[:, :64].mT)
    means, cov, logw = conditional(x, law, rc)
    mean = (logw.exp()[..., None] * means).sum(1)
    centered = means - mean[:, None]
    var = (
        (cov + centered[..., None] * centered[..., None, :])
        * logw.exp()[..., None, None]
    ).sum(1)
    y = x[torch.arange(len(x), device=x.device), 64:, rc]
    n = (
        -torch.logsumexp(
            logw
            + torch.distributions.MultivariateNormal(means, cov).log_prob(y[:, None]),
            -1,
        )
        / 8
    )
    bg = (
        2 * torch.log1p(y.square() / 27) - math.log(2 / (3 * math.pi * math.sqrt(3)))
    ).mean(-1)
    return mean, var, n, bg, score(net.features(x, law))


@torch.no_grad()
def probes():
    history = []
    rows = []
    auc = []
    for seed in SEEDS:
        old, _ = receiver("envelope_full", seed, "source")
        unit = calibration("envelope_full", seed, "source")
        for init in ("source", "random"):
            net, _ = parent("full", seed, init)
            for name, x in normals():
                if name.startswith("source") and not name.endswith("-0"):
                    continue
                x = x[:4].contiguous()
                rc = (torch.arange(len(x), device=x.device) * 3 + 1) % x.shape[-1]
                ix = torch.arange(len(x), device=x.device)
                for version in [init, "receiver"] if init == "source" else [init]:
                    for offset in (0.0, 1.0):
                        z = x.clone()
                        z[ix, :64, rc] += offset
                        if version == "receiver":
                            mu, p, *_ = old.physical(z)
                            residual = z[:, 64:].mT - mu
                            energy = (
                                residual.unsqueeze(-2) @ p @ residual.unsqueeze(-1)
                            )[..., 0, 0]
                            m = mu[ix, rc]
                            pr = p[ix, rc]
                            s = receiver_score(energy, unit)
                        else:
                            m, v, _, _, s = moments(z, net, rc)
                            pr = torch.linalg.inv(v)
                        if offset == 0:
                            m0, p0, s0 = m, pr, s
                        else:
                            for i in range(len(x)):
                                history.append(
                                    dict(
                                        seed=seed,
                                        model=version,
                                        record=name,
                                        window=i,
                                        receiver=int(rc[i]),
                                        delta_mean=float((m - m0)[i].mean()),
                                        mean_rms=float(
                                            (m - m0)[i].square().mean().sqrt()
                                        ),
                                        relative_precision_change=float(
                                            (pr - p0)[i].norm() / p0[i].norm()
                                        ),
                                        score_before=float(s0[i]),
                                        score_after=float(s[i]),
                                    )
                                )
            for bank, start in [("archived", 680001), ("new_draw", 848021)]:
                for lag in (4, 8, 16):
                    for noise in (0.04, 0.4):
                        obs = {}
                        for view in ("clean", "propagated", "delay", "weak"):
                            x, ids = records(start, 96, lag, noise, view)
                            rc, driver = ids[:, 4], ids[:, 0]
                            i = torch.arange(len(x), device=x.device)
                            m, v, n, b, s = moments(x, net, rc)
                            z = x.clone()
                            z[i, 64 - lag : 72 - lag, driver] += 0.01
                            mp = moments(z, net, rc)[0]
                            pick = relation(x[:, :64].mT, lag)[0][i, rc]
                            vals = {
                                "MSE": (m - x[i, 64:, rc]).square().mean(-1),
                                "variance": v.diagonal(dim1=-2, dim2=-1).mean(-1),
                                "selected": (pick == driver).float(),
                                "effective_gain": (mp - m).mean(-1) / 0.01,
                                "N": n,
                                "B": b,
                                "minus_B": -b,
                                "S": n - b,
                                "system": s,
                            }
                            obs[view] = {k: a.cpu().numpy() for k, a in vals.items()}
                            rows.append(
                                dict(
                                    seed=seed,
                                    init=init,
                                    bank=bank,
                                    lag=lag,
                                    noise=noise,
                                    view=view,
                                    **{k: float(a.mean()) for k, a in vals.items()},
                                    RMSE=float(vals["MSE"].mean().sqrt()),
                                )
                            )
                        for pos, neg in [
                            ("delay", "propagated"),
                            ("delay", "clean"),
                            ("weak", "clean"),
                        ]:
                            for k in ("N", "B", "minus_B", "S", "system"):
                                a, b = obs[pos][k], obs[neg][k]
                                auc.append(
                                    dict(
                                        seed=seed,
                                        init=init,
                                        bank=bank,
                                        lag=lag,
                                        noise=noise,
                                        contrast=pos + "-" + neg,
                                        read=k,
                                        auc=roc_auc_score(
                                            np.r_[np.ones(96), np.zeros(96)],
                                            np.r_[a, b],
                                        ),
                                    )
                                )
    for name, r in [
        ("history_shift", history),
        ("local_chain", rows),
        ("chain_auc", auc),
    ]:
        pd.DataFrame(r).to_csv(OUT / (name + ".csv"), index=False)


def analyze(path):
    measure(path)
    j = json.loads(path.read_text())
    z = np.load(path.with_name("scores.npz"))
    y = labels(j["task"])
    rows = []
    for k, v in z.items():
        key, p = k.rsplit("_", 1)
        i, l = j["input"]["panels"][p]
        for event in (0, 1):
            data = v[y[i:l] == event]
            rows.append(
                dict(
                    task=j["task"],
                    seed=j["seed"],
                    variant=j["variant"],
                    panel=p,
                    read=key,
                    event=event,
                    n=len(data),
                    mean=data.mean(dtype=np.float64),
                    p05=np.quantile(data, 0.05),
                    median=np.median(data),
                    p95=np.quantile(data, 0.95),
                )
            )
    pd.DataFrame(rows).to_csv(path.with_name("distributions.csv"), index=False)


def collect():
    with ProcessPoolExecutor(12) as pool:
        while True:
            paths = list((OUT / "attribution").glob("*/*/receipt.json"))
            list(
                pool.map(
                    analyze,
                    [p for p in paths if not p.with_name("distributions.csv").exists()],
                )
            )
            if len(paths) == 93:
                break
            sleep(2)
    for name in ("metrics", "distributions"):
        pd.concat(
            [pd.read_csv(p.with_name(name + ".csv")) for p in sorted(paths)]
        ).to_csv(OUT / ("attribution_" + name + ".csv"), index=False)


if __name__ == "__main__":
    (probes if sys.argv[1] == "probes" else collect)()
