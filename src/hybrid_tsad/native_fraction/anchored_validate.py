"""Footprint-disjoint residual validation and target-decoder derivative checks."""

import json
import numpy as np
import pandas as pd
import torch
from .anchored_cross import OUT
from .anchored_model import parent, visible_weights
from .anchored_checks import diagnostic
from .anchored_adapt import collect, compute, start, calibration, score, tref
from .revision_tail import groups
from .train import write
from .reference_score import local, pool


def holdout():
    records = groups("source")["select"]
    rng = np.random.default_rng(88201)
    for domain, rs in zip(("TEP", "HAI"), records):
        masks = [np.ones(len(r), dtype=bool) for r in rs]
        # Reproduce exactly the normal selector's window starts, including its RNG consumption.
        for _ in range(64):
            j = int(rng.integers(len(rs)))
            a = int(rng.integers(len(rs[j]) - 71))
            masks[j][a : a + 72] = False
        for j, r in enumerate(rs):
            starts = np.arange(0, len(r) - 71, 72)
            starts = starts[
                np.array([masks[j][i : i + 72].all() for i in starts], dtype=bool)
            ]
            # Some short TEP runs have no 72-point remainder on this grid.
            if not len(starts):
                legal = np.flatnonzero(
                    np.convolve(masks[j].astype(int), np.ones(72, dtype=int), "valid")
                    == 72
                )
                if len(legal):
                    starts = legal[:1]
            if not len(starts):
                continue
            starts = starts[
                np.unique(
                    np.linspace(0, len(starts) - 1, min(128, len(starts)), dtype=int)
                )
            ]
            yield (
                domain,
                j,
                starts,
                torch.as_tensor(
                    r[starts[:, None] + np.arange(72)],
                    device="cuda",
                    dtype=torch.float32,
                ),
            )


@torch.no_grad()
def adapter_effects(m, seed, panels):
    rows = []
    for task, _, _, x in panels:
        path = OUT / "banks" / task / f"endpoint_{seed}_fresh" / "receipt.json"
        if task == "HAI":
            continue
        receipt = json.loads(path.read_text())
        f = m.fields(x)
        mu = m.mean(f)
        weights = visible_weights(f[3], m.lag_bias, f[4])
        valid = f[4].any(-2)
        for method, state in receipt["params"].items():
            if method == "Z":
                continue
            w = torch.as_tensor(state, device=x.device)
            a = visible_weights(f[3], w[-4:], f[4])
            dm = ((m.mean(f, w) - mu) / f[1]).square().mean().sqrt()
            tv = (a - weights).abs().sum(-2) / 2
            switched = a.argmax(-2) != weights.argmax(-2)
            rows.append(
                dict(
                    task=task,
                    seed=seed,
                    method=method,
                    windows=len(x),
                    conditional_mean_rms=float(dm),
                    mean_lag_tv=float(tv.mean()),
                    active_leads=int(valid.sum()),
                    changed_top_lag=float(switched[valid].float().mean())
                    if valid.any()
                    else 0.0,
                )
            )
    return rows


def run():
    rows = []
    panels = list(holdout())
    checks = []
    effects = []
    # All target normal SELECT footprints are independent of these source-model fits.
    for domain in ("PSM", "SWAT", "SMD"):
        from ..left_smd28_author import bindings
        from pathlib import Path

        names = list(bindings(Path.cwd())) if domain == "SMD" else [domain]
        for name, rec in zip(names, groups(domain)["select"][0], strict=True):
            starts = np.unique(
                np.linspace(0, len(rec) - 72, min(96, len(rec) // 72), dtype=int)
            )
            panels.append(
                (
                    name,
                    0,
                    starts,
                    torch.as_tensor(
                        rec[starts[:, None] + np.arange(72)],
                        device="cuda",
                        dtype=torch.float32,
                    ),
                )
            )
    for seed in (2025, 2026, 2027):
        for arm in ("endpoint", "joint", "history", "time"):
            m, _ = parent(arm, seed)
            ref = calibration(arm, seed, "fresh")
            for domain, j, a, x in panels:
                z, mu, f = diagnostic(m, x)
                with torch.no_grad():
                    y = x[:, 64:].transpose(1, 2)
                    r = y - mu
                    var = f[8][..., None] * torch.linalg.inv(f[7]).diagonal(
                        dim1=-2, dim2=-1
                    )
                    err = r.cpu().numpy()
                    vv = var.cpu().numpy()
                    e = local(z, ref)
                    ix = np.searchsorted(ref["cuts"], z[..., 4], side="right")
                    for k in range(4):
                        sel = ix == k
                        if sel.any():
                            rows.append(
                                (
                                    arm,
                                    seed,
                                    domain,
                                    j,
                                    int(a[0]),
                                    int(a[-1] + 72),
                                    len(a),
                                    k,
                                    int(sel.sum()),
                                    (err[sel] ** 2).mean(),
                                    vv[sel].mean(),
                                    (
                                        np.abs(err[sel])
                                        <= 1.64485363 * np.sqrt(vv[sel])
                                    ).mean(),
                                    z[..., 0][sel].mean(),
                                    (e[sel] > 1).mean(),
                                )
                            )
            if arm == "endpoint":
                effects.extend(adapter_effects(m, seed, panels))
                x = panels[-1][-1][:8]
                features = collect(m, x)
                w = start(m).requires_grad_()
                q, ls = compute(features, w)
                s1 = score(q, ls, tref(ref))
                z, _, _ = diagnostic(m, x)
                expected = pool(local(z, ref))
                np.testing.assert_allclose(
                    s1.detach().cpu().numpy(), expected, rtol=2e-4, atol=3e-5
                )
                g = torch.autograd.grad(q.mean(), w)[0]
                mu, p, _, _ = m.conditional(x)
                r = x[:, 64:].transpose(1, 2) - mu
                real = (r.unsqueeze(-2) @ p @ r.unsqueeze(-1)).mean()
                direct = torch.cat(
                    [
                        x.flatten()
                        for x in torch.autograd.grad(
                            real, [m.mean_map.weight, m.output_bias, m.lag_bias]
                        )
                    ]
                )
                torch.testing.assert_close(g, direct, rtol=0.001, atol=1e-5)
                with torch.no_grad():
                    before = p.clone()
                    m.lag_bias[0].add_(0.25)
                    after = m.conditional(x)[1]
                    m.lag_bias[0].sub_(0.25)
                assert torch.equal(before, after)
                checks.append(
                    dict(
                        seed=seed,
                        score_error=float(
                            np.max(abs(s1.detach().cpu().numpy() - expected))
                        ),
                        gradient_error=(g - direct).abs().max().item(),
                        lag_gradient_norm=g[-4:].norm().item(),
                        precision_change=0,
                    )
                )
    pd.DataFrame(
        rows,
        columns="arm seed domain record first end windows scale_bin receivers mse variance coverage90 energy upper_rate".split(),
    ).to_csv(OUT / "disjoint.csv", index=False)
    pd.DataFrame(effects).to_csv(OUT / "adapt_effects.csv", index=False)
    write(OUT / "adapt_checks.json", checks)


if __name__ == "__main__":
    run()
