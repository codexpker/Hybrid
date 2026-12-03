"""Frozen receiver means and a source-fitted, relation-conditioned physical residual scale."""

from functools import lru_cache
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
from scipy.optimize import minimize
from .receiver_model import parent
from .receiver_score import simple
from .anchored_cross import packed, fit_refs, bank
from .reference_score import local, pool
from .revision_tail import groups
from .train import ROOT, batches, write, digest

OUT = Path("results/relation_residual_scale")
READOUTS = ("network", "simple", "conditional")
FEATURES = [
    "mass_lag0",
    "mass_lag4",
    "mass_lag8",
    "mass_lag16",
    "active_mass",
    "validation_log_risk",
    "relation_drift",
    "log_peak_leverage",
    "abs_correlation",
    "mean_gain",
    "offset_gain",
    "level_projection",
    "log_history_scale",
]


def parts(m, x, *, decoder_cache=False):
    base, s, p, order, phi, d, limits, alpha, ids, details = m.parts(
        x, relation_details=True
    )
    gain = 2 * m.mean_map(phi).tanh()
    delta = gain[..., :1] * d
    dc = delta.mean(-1, True)
    center = dc + gain[..., 1:]
    clipped = center.clamp(limits[..., :1], limits[..., 1:])
    mu = base + s * (delta - dc + clipped)
    h = x[:, :64].transpose(1, 2)
    ls = (h.var(-1, correction=0) + 0.01).log() / 2
    normal, vc = simple("source")
    v0 = vc[torch.bucketize(ls.contiguous(), normal.cuts)]
    vis, cred, risk, drift, leverage, corr = details.unbind(-1)
    mass = alpha * vis
    effective = alpha * cred

    def wmean(a):
        return (effective * a).sum(-1) / effective.sum(-1).clamp_min(1e-8)

    # risk is in local receiver-scale units. Log relative risk has the same units as the variance offset.
    rel = risk * s.square() / v0[..., None]
    features = torch.cat(
        (
            mass,
            (effective.sum(-1, True)),
            torch.stack(
                (
                    wmean((rel + 1e-6).log()),
                    wmean(drift),
                    wmean(leverage.log1p()),
                    wmean(corr),
                ),
                -1,
            ),
            gain,
            (center - clipped).abs().log1p(),
            ls[..., None],
        ),
        -1,
    )
    result = mu, p / s[..., None].square(), v0, ls, features, ids
    if decoder_cache:
        return result, (base, s, phi, d, limits, center, clipped)
    return result


def variance(x, v0, fit):
    def vector(name):
        return torch.as_tensor(fit[name], device=x.device, dtype=x.dtype)

    z = ((x - vector("center")) / vector("spread")).clamp(-6, 6)
    linear = z @ vector("coef")[1:] + fit["coef"][0]
    return v0 * (6 * (linear / 6).tanh()).exp()


def response(m, x, fit):
    mu, p, v0, ls, z, ids = parts(m, x)
    r = x[:, 64:].transpose(1, 2) - mu
    ss = r.square().sum(-1)
    vc = variance(z, v0, fit)
    q = {
        "network": (r.unsqueeze(-2) @ p @ r.unsqueeze(-1))[..., 0, 0],
        "simple": ss / v0,
        "conditional": ss / vc,
    }
    return r, p, v0, vc, ls, z, q


@torch.no_grad()
def learn(arm, seed):
    path = OUT / "models" / f"{arm}_{seed}.json"
    m, sha = parent(arm, seed)
    if path.exists():
        assert json.loads(path.read_text())["parent"] == sha
        return
    tic = time.monotonic()
    rows = []
    ratios = []
    rng = np.random.default_rng(317041)
    for _ in range(96):
        for x in batches(groups("source")["fit"], rng, 24):
            mu, _, v0, _, z, _ = parts(m, x)
            # Supervision is the final clipped network forecast error, not sender validation error.
            ratio = (x[:, 64:].transpose(1, 2) - mu).square().mean(-1) / v0
            i = torch.as_tensor(
                rng.integers(x.shape[-1], size=(len(x), 32)), device=x.device
            )
            rows.append(
                z.gather(1, i[..., None].expand(-1, -1, z.shape[-1]))
                .cpu()
                .numpy()
                .reshape(-1, len(FEATURES))
            )
            ratios.append(ratio.gather(1, i).cpu().numpy().ravel())
    X = np.concatenate(rows).astype(float)
    y = np.concatenate(ratios).astype(float)
    center = X.mean(0)
    spread = np.maximum(X.std(0), 0.05)
    X = np.column_stack([np.ones(len(y)), np.clip((X - center) / spread, -6, 6)])

    def loss(b):
        t = np.tanh((X @ b) / 6)
        logvar = 6 * t
        energy = y * np.exp(-logvar)
        reg = 0.03 * b.copy()
        reg[0] = 0
        return 0.5 * np.mean(logvar + energy) + 0.5 * b @ reg, X.T @ (
            0.5 * (1 - energy) * (1 - t * t)
        ) / len(y) + reg

    b = np.zeros(X.shape[1])
    res = minimize(
        loss,
        b,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-7},
    )
    assert res.success and np.isfinite(res.x).all(), res.message
    fit = dict(
        arm=arm,
        seed=seed,
        parent=sha,
        features=FEATURES,
        center=center.tolist(),
        spread=spread.tolist(),
        coef=res.x.tolist(),
        fit_receiver_draws=len(y),
        iterations=int(res.nit),
        initial_objective=loss(b)[0],
        final_objective=res.fun,
    )

    def calc(w):
        *_, ls, z, q = response(m, w, fit)
        return {k: (packed(v, ls),) for k, v in q.items()}

    fit["refs"] = fit_refs(calc, READOUTS)
    fit["seconds"] = time.monotonic() - tic
    write(path, fit)


@lru_cache(8)
def fitted(arm, seed):
    path = OUT / "models" / f"{arm}_{seed}.json"
    f = json.loads(path.read_text())
    m, sha = parent(arm, seed)
    assert sha == f["parent"]
    return m, f


@torch.no_grad()
def public(arm, seed, shard, shards):
    m, f = fitted(arm, seed)
    keys = READOUTS if arm == "endpoint" else ("conditional",)

    def score(w):
        *_, ls, z, q = response(m, w, f)
        return {k: pool(local(packed(q[k], ls), f["refs"][k])) for k in keys}

    for inp in sorted((ROOT / "inputs").iterdir())[shard::shards]:
        p = OUT / "banks" / inp.name / f"{arm}_{seed}"
        if (p / "receipt.json").exists():
            receipt = json.loads((p / "receipt.json").read_text())
            if (
                receipt["parent"] != digest(OUT / "models" / f"{arm}_{seed}.json")
                or receipt["input"] != json.loads((inp / "identity.json").read_text())
                or receipt["bank"] != digest(p / "scores.npz")
            ):
                raise ValueError(f"Incompatible saved bank at {p}")
            continue
        bank(
            p,
            inp,
            arm,
            seed,
            digest(OUT / "models" / f"{arm}_{seed}.json"),
            score,
            keys,
            panels=("public",),
        )
        print(inp.name, arm, seed, flush=True)


if __name__ == "__main__":
    action, arm = sys.argv[1:3]
    for seed in map(int, sys.argv[3:6]):
        if action == "fit":
            learn(arm, seed)
        elif action == "public":
            public(arm, seed, int(sys.argv[6]), int(sys.argv[7]))
        else:
            raise ValueError(action)
