"""Identify the directions and the incentive induced by the archived reversal task."""

from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from .common import (
    BLOCK,
    COMP,
    LAYER,
    OLD,
    SEEDS,
    bank,
    cfg,
    close,
    digest,
    factors,
    index,
    read,
    table,
    win,
)
from .statistics import auc, exp_draw, intervals


def records(domain, seed):
    if domain in ("TEP", "HAI"):
        j = int(domain == "HAI")
        name = f"fit{seed}_{j}"
        path = Path(f"results/lag_masked_v1/plans/{seed}_adapt_2000_8.npz")
        assert digest(path) == index()[name]["plan"] == cfg(seed)["source_plan"]
        with np.load(path) as a:
            ids, ends = a[f"id{j}"].ravel(), a[f"end{j}"].ravel()
        u = bank(name)
    elif domain == "HAI_holdout":
        with np.load(LAYER / "HAI.npz") as a:
            ends, u = a["ends"], a["u"]
        ids = np.zeros_like(ends)
    else:
        from ..time_adapt import Pool

        pool = Pool(domain)
        name = f"{domain}_adapt"
        assert pool.identity == index()[name]["plan"]
        ids, ends = pool.ids.ravel(), pool.ends.ravel()
        u = bank(name)
    assert len(u) == len(ids) == len(ends)
    return u, ids.astype(np.int64) * 10**9 + ends // BLOCK


def run():
    raw, scales, gradients, layers = [], [], [], []
    cache = {}
    for seed in SEEDS:
        q, k, w = factors(seed)
        fit = np.concatenate([bank(f"fit{seed}_{j}")[:, 0] for j in range(2)])
        close(q, np.maximum(0.01, np.quantile(fit, 0.75, axis=0)), 1e-6)
        close(w, softmax(cfg(seed)["logits"]))
        for domain in ("TEP", "HAI", "HAI_holdout", "PSM", "SMD"):
            if domain not in cache or domain in ("TEP", "HAI"):
                cache[domain] = records(domain, seed)
            pair, blocks = cache[domain]
            n = len(pair)
            key = dict(domain=domain, seed=seed, n=n, blocks=len(np.unique(blocks)))
            x = pair.astype(float) / q
            vals = np.concatenate(
                [pair, x.mean(-1, keepdims=True), (x @ w)[..., None]], 2
            )
            delta = vals[:, 1] - vals[:, 0]
            outcomes = np.column_stack([delta, win(delta)])
            draws, tiny = exp_draw(outcomes, blocks, ("proxy", domain))
            ci = intervals(draws)
            scaled = x[:, 1] - x[:, 0]
            margin = scaled.mean(1)
            # Closed form of the existing negative-margin softplus derivative at equal logits.
            grad = -0.25 * ((scaled - margin[:, None]) * expit(-margin)[:, None]).mean(
                0
            )
            for j, name in enumerate((*COMP, "R0", "R")):
                v = delta[:, j]
                raw.append(
                    dict(
                        **key,
                        score=name,
                        gap=v.mean(),
                        median=np.median(v),
                        win=win(v).mean(),
                        strict_win=(v > 0).mean(),
                        ties=(v == 0).mean(),
                        auc=auc(vals[:, 1, j], vals[:, 0, j]),
                        lo_gap=ci[0, j] if not tiny else None,
                        hi_gap=ci[1, j] if not tiny else None,
                        lo_win=ci[0, 6 + j] if not tiny else None,
                        hi_win=ci[1, 6 + j] if not tiny else None,
                    )
                )
                if j < 4:
                    # A positive scalar leaves ordering unchanged.
                    close(raw[-1]["auc"], auc(x[:, 1, j], x[:, 0, j]), 1e-12)
                    scales.append(
                        dict(
                            **key,
                            component=name,
                            q=q[j],
                            k=k,
                            w=w[j],
                            raw=v.mean(),
                            q_gap=scaled[:, j].mean(),
                            equal_term=k * 0.25 * scaled[:, j].mean(),
                            fit_term=k * w[j] * scaled[:, j].mean(),
                            initial_grad=grad[j],
                        )
                    )
            if domain == "HAI_holdout":
                with np.load(LAYER / "HAI.npz") as z:
                    views = z["views"]
                for layer, v in (
                    ("view", views),
                    ("channel", views.mean(2)),
                    ("system", pair),
                ):
                    diff = v[:, 1] - v[:, 0]
                    for j, name in enumerate(COMP):
                        d = diff[..., j].reshape(n, -1)
                        layers.append(
                            dict(
                                **key,
                                component=name,
                                stage=layer,
                                gap=d.mean(),
                                paired_win=win(d).mean(),
                                ties=(d == 0).mean(),
                            )
                        )
        for stage in ("Z", "S", "PSM", "SMD"):
            c = read(OLD / f"{seed}_{stage}.json")
            for j, name in enumerate(COMP):
                gradients.append(
                    dict(
                        seed=seed,
                        stage=stage,
                        component=name,
                        q=q[j],
                        k=k,
                        initial_grad=np.mean(
                            [
                                r["initial_grad"]
                                for r in scales
                                if r["seed"] == seed
                                and r["domain"] in ("TEP", "HAI")
                                and r["component"] == name
                            ]
                        ),
                        weight=c["weights"][j],
                        logit=c["logits"][j],
                    )
                )
    for name, data in [
        ("proxy", raw),
        ("proxy_scale", scales),
        ("proxy_stages", layers),
        ("head", gradients),
    ]:
        table(name, data)
    print("Source FIT, separate HAI thresholds and target exposures checked.")


if __name__ == "__main__":
    run()
