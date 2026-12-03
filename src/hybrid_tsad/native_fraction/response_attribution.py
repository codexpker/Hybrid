"""Fixed-model mean/precision/calibration crossover and sealed plateau interventions."""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .metric_shape import load, quantities, quadratic
from .operating_state import parent, SEEDS
from .operating_probe import regime
from .anchored_probe import records
from .anchored_cross import packed
from .revision_tail import reference, groups
from .reference_score import local
from .train import batches

OUT = Path("results/receiver_response")


@torch.no_grad()
def predictions(x, seed):
    old, cfg = load(seed, "fresh")
    ls, r, a, _, _, vs, *_ = quantities(x, old, cfg)
    y = x[:, 64:].mT
    means = {"directional": y - r}
    prec = {"directional": a / vs["A_drop"][..., None, None]}
    m, _ = parent("adaptive", seed)
    f, d, v, p, _ = m.components(x)
    c = m.coefficients(f)
    mu = d + c[..., :1] + (c[..., 1:, None] * v).sum(-2)
    means["operating"] = mu
    prec["operating"] = p
    h = x[:, :64].mT
    base = h.mean(-1, True)
    s = (h.var(-1, correction=0, keepdim=True) + 0.01).sqrt()
    val, *_ = m.candidates(x, h, base, s)
    raw = torch.stack(val, -2) * s[..., None]
    means["restore_dc"] = mu + (raw.mean(-1) * c[..., 1:]).sum(-1, True)
    result = {}
    for k, mean in means.items():
        for j, P in prec.items():
            if k == "restore_dc" and j != "operating":
                continue
            err = y - mean
            result[k, j] = (
                packed(quadratic(err, P), ls),
                err.square().mean(-1).cpu().numpy(),
            )
    return result


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    traces = []
    normal = []
    gates = []
    for seed in SEEDS:
        samples = {}
        rng = np.random.default_rng(34027)
        for _ in range(32):
            for x in batches(groups("source")["fit"], rng, 32):
                ix = rng.integers(x.shape[-1], size=(len(x), 32))
                for key, (q, e) in predictions(x, seed).items():
                    samples.setdefault(key, []).append(
                        np.take_along_axis(q, ix[..., None], axis=1)
                    )
        refs = {
            k: (
                reference(np.concatenate(v)),
                max(1e-6, np.quantile(np.log1p(np.concatenate(v)[..., 0] / 8), 0.95)),
            )
            for k, v in samples.items()
        }
        for domain, x in enumerate(
            batches(groups("source")["select"], np.random.default_rng(88201), 64)
        ):
            for (mean, precision), (q, e) in predictions(x, seed).items():
                normal.append(
                    dict(
                        seed=seed,
                        source=domain,
                        mean=mean,
                        precision=precision,
                        mse=e.mean(),
                        q_median=np.median(q[..., 0]),
                        q99=np.quantile(q[..., 0], 0.99),
                    )
                )
        m, _ = parent("adaptive", seed)
        for lag in (4, 8, 16):
            for noise in (0.04, 0.4):
                vals = {}
                for view in ("clean", "propagated", "delay"):
                    x, ids = records(680001, 96, lag, noise, view)
                    rc = ids[:, 4].cpu().numpy()
                    if lag == 4 and view == "propagated":
                        w = x.detach().requires_grad_()
                        mu, p, o, f, c = m.distribution_block(w)
                        b = torch.arange(len(w), device=w.device)
                        grad = torch.autograd.grad(mu[b, ids[:, 4]].mean(-1).sum(), w)[
                            0
                        ]
                        gates.append(
                            dict(
                                seed=seed,
                                noise=noise,
                                level_identity_error=float(
                                    (mu.mean(-1) - c[..., 0]).abs().max().detach()
                                ),
                                current_block_level_gradient=float(
                                    grad[:, 64:].abs().max()
                                ),
                            )
                        )
                    for key, (q, e) in predictions(x, seed).items():
                        ref, g = refs[key]
                        for cal, loc in [
                            ("bins", local(q, ref)),
                            ("global", np.log1p(q[..., 0] / 8) / g),
                        ]:
                            k = math.ceil(math.sqrt(loc.shape[1]))
                            top = np.argsort(-loc, axis=1, kind="stable")[:, :k]
                            hit = (top == rc[:, None]).any(1)
                            system = np.take_along_axis(loc, top, axis=1).mean(1)
                            vals[view, key, cal] = (
                                loc[np.arange(len(rc)), rc],
                                system,
                                hit.mean(),
                            )
                for key, cal in [(k, c) for k in refs for c in ("bins", "global")]:
                    for neg in ("clean", "propagated"):
                        pos = vals["delay", key, cal]
                        n = vals[neg, key, cal]

                        def auc(i):
                            return roc_auc_score(
                                np.repeat([1, 0], 96), np.r_[pos[i], n[i]]
                            )

                        rows.append(
                            dict(
                                seed=seed,
                                lag=lag,
                                noise=noise,
                                mean=key[0],
                                precision=key[1],
                                cal=cal,
                                against=neg,
                                local=auc(0),
                                system=auc(1),
                                delay_hit=pos[2],
                                control_hit=n[2],
                            )
                        )
        bank, rc = regime(721031, 96)
        b = torch.arange(96, device=rc.device)
        with torch.no_grad():
            for end in (120, 191):
                features = {}
                for view, x in bank.items():
                    w = x[:, end - 71 : end + 1]
                    f, d, v, p, o = m.components(w)
                    features[view] = f
                for view, f in features.items():
                    ref = features["propagated"]
                    x = bank[view][:, end - 71 : end + 1]
                    h = x[:, :64].mT
                    own = h[b, rc].mean(-1)
                    # Direct role/readout and scene substitutions on the same receiver.
                    for name, lv, scene in [
                        ("observed", f[2], f[0]),
                        ("legal_role", ref[2], f[0]),
                        ("legal_scene", f[2], ref[0]),
                        (
                            "legal_intercept",
                            torch.cat((ref[2][..., :1], f[2][..., 1:]), -1),
                            f[0],
                        ),
                    ]:
                        val = lv[..., 0] + (lv[..., 1:] * scene[:, None]).sum(-1)
                        for i in range(96):
                            traces.append(
                                dict(
                                    seed=seed,
                                    record=721031 + i,
                                    end=end,
                                    view=view,
                                    swap=name,
                                    own_history=float(own[i]),
                                    ols_receiver_center=float(
                                        h[i, rc[i], 16:48].mean()
                                    ),
                                    intercept=float(lv[i, rc[i], 0]),
                                    level=float(val[i, rc[i]]),
                                    actual=float(x[i, 64:, rc[i]].mean()),
                                )
                            )
    for name, records_ in [
        ("cross", rows),
        ("normal_cross", normal),
        ("level_identity", gates),
        ("old_plateau_trace", traces),
    ]:
        pd.DataFrame(records_).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    run()
