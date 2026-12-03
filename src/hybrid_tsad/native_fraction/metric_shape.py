"""Matched frozen physical metrics. Candidate A_drop is fixed across domains and modes."""

import json
import time
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from scipy.optimize import minimize
from .relation_scale import parts, variance, fitted, FEATURES
from .receiver_model import parent
from .anchored_cross import fit_refs, packed
from .revision_tail import groups
from .train import batches, write

OUT = Path("results/receiver_metric_shape")
CANDIDATE = "A_drop"
CUT = FEATURES.index("level_projection")


def shape(p):
    # Invert an SPD eight-dimensional physical precision per receiver.
    inverse, info = torch.linalg.inv_ex(p)
    v = inverse.diagonal(dim1=-2, dim2=-1).mean(-1)
    return v[..., None, None] * p, v


def quadratic(r, p):
    return (r.unsqueeze(-2) @ p @ r.unsqueeze(-1))[..., 0, 0]


def model(seed, init):
    return parent("endpoint", seed, "source", init)


def fit_path(seed, init):
    return OUT / "models" / f"{init}_{seed}.json"


@lru_cache(8)
def load(seed, init):
    cfg = json.loads(fit_path(seed, init).read_text())
    m, sha = model(seed, init)
    assert sha == cfg["parent"]
    return m, cfg


def regress(x, y, center, spread, drop):
    design = np.column_stack((np.ones(len(y)), np.clip((x - center) / spread, -6, 6)))
    if drop:
        design[:, 1 + CUT] = 0

    def loss(b):
        t = np.tanh(design @ b / 6)
        e = y * np.exp(-6 * t)
        reg = 0.03 * b.copy()
        reg[0] = 0
        return 0.5 * np.mean(6 * t + e) + 0.5 * b @ reg, design.T @ (
            0.5 * (1 - e) * (1 - t * t)
        ) / len(y) + reg

    sol = minimize(
        loss,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-7},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return dict(
        center=center.tolist(),
        spread=spread.tolist(),
        coef=sol.x.tolist(),
        iterations=sol.nit,
    )


def quantities(x, m, cfg):
    result, details = parts(m, x, decoder_cache=True)
    mu, p, v0, ls, z, _ = result
    r = x[:, 64:].transpose(1, 2) - mu
    a, vold = shape(p)
    eu = r.square().sum(-1)
    aq = quadratic(r, a)
    qs = {}
    vs = {}
    for name, f in cfg["fits"].items():
        v = variance(z, v0, f)
        qs[name] = (aq if name.startswith("A_") else eu) / v
        vs[name] = v
    if "I_keep" in vs:
        # Direct interventions use the existing isotropic fit without re-optimization.
        f = cfg["fits"]["I_keep"]
        mask = z.clone()
        mask[..., CUT] = f["center"][CUT]
        vs["I_center"] = variance(mask, v0, f)
        qs["I_center"] = eu / vs["I_center"]
        vs["A_transfer"] = vs["I_keep"]
        qs["A_transfer"] = aq / vs["A_transfer"]
    return ls, r, a, vold, qs, vs, details, z


@torch.no_grad()
def fit(seed, init):
    start = time.monotonic()
    m, sha = model(seed, init)
    path = fit_path(seed, init)
    if path.exists():
        assert json.loads(path.read_text())["parent"] == sha
        return
    rng = np.random.default_rng(317041)
    xs = []
    ys = []
    ys_a = []
    for _ in range(96):
        for x in batches(groups("source")["fit"], rng, 24):
            mu, p, v0, ls, z, _ = parts(m, x)
            r = x[:, 64:].transpose(1, 2) - mu
            a, _ = shape(p)
            ix = torch.as_tensor(
                rng.integers(x.shape[-1], size=(len(x), 32)), device=x.device
            )
            xs.append(
                z.gather(1, ix[..., None].expand(-1, -1, len(FEATURES)))
                .cpu()
                .numpy()
                .reshape(-1, len(FEATURES))
            )
            for dest, val in [
                (ys, r.square().mean(-1) / v0),
                (ys_a, quadratic(r, a) / (8 * v0)),
            ]:
                dest.append(val.gather(1, ix).cpu().numpy().ravel())
    x = np.concatenate(xs).astype(float)
    ye = np.concatenate(ys).astype(float)
    ya = np.concatenate(ys_a).astype(float)
    center = x.mean(0)
    spread = np.maximum(x.std(0), 0.05)
    fits = {}
    if init == "fresh":
        _, prior = fitted("endpoint", seed)
        assert sha == prior["parent"] and np.allclose(center, prior["center"])
        fits["I_keep"] = {k: prior[k] for k in ["center", "spread", "coef"]}
        fits["I_drop"] = regress(x, ye, center, spread, True)
        fits["A_keep"] = regress(x, ya, center, spread, False)
    fits[CANDIDATE] = regress(x, ya, center, spread, True)
    cfg = dict(seed=seed, init=init, parent=sha, fits=fits, source_draws=len(x))
    keys = list(fits) + (["I_center", "A_transfer"] if init == "fresh" else [])

    def calc(w):
        ls, _, _, _, qs, *_ = quantities(w, m, cfg)
        return {k: (packed(qs[k], ls),) for k in keys}

    cfg["refs"] = fit_refs(calc, keys)
    if init == "fresh":
        cfg["refs"]["I_keep"] = prior["refs"]["conditional"]
        for k in ["I_center", "A_transfer"]:
            cfg["refs"][k + "_direct"] = cfg["refs"]["I_keep"]
    cfg["seconds"] = time.monotonic() - start
    write(path, cfg)


if __name__ == "__main__":
    import sys

    for seed in map(int, sys.argv[1:]):
        for init in ("fresh", "random"):
            fit(seed, init)
