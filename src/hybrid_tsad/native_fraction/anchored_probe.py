"""Matched information oracles for both receivers and drivers of the fixed delay bank."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .receiver_probe import generate
from .anchored_model import parent, visible_weights
from .anchored_cross import OUT, packed
from .anchored_adapt import calibration
from .anchored_checks import diagnostic
from .reference_score import local, pool
from .revision_tail import reference


def records(first, count, lag, noise, edit):
    samples = [generate(first + i, lag, noise, edit) for i in range(count)]
    w = torch.as_tensor(np.stack([s[0][-72:] for s in samples]), device="cuda")
    # Recover the generator mapping only to compute the diagnostic oracle.
    perms = []
    for i in range(count):
        rng = np.random.default_rng(first + i)
        rng.normal(size=(192, 4))
        rng.normal(size=(192, 4))
        perms.append(np.argsort(rng.permutation(8)))
    ix = torch.as_tensor(np.stack(perms), device=w.device)
    assert list(ix[:, 4].cpu().numpy()) == [s[2] for s in samples]
    return w, ix


def oracle(w, ids, lag, noise, have_peers, *, receiver_arrays=False):
    raw = w.gather(-1, ids[:, None].expand_as(w))
    mean = torch.zeros_like(raw[:, 64:])
    var = torch.ones_like(mean)
    for j in range(8):
        t = 64 + j
        if have_peers or t - lag < 64:
            mean[:, j, 4:] = 0.8 * raw[:, t - lag, :4]
            var[:, j, 4:] = noise**2
        else:
            var[:, j, 4:] = 0.64 + noise**2
        if have_peers and t + lag < 72:
            mean[:, j, :4] = 0.8 * raw[:, t + lag, 4:] / (0.64 + noise**2)
            var[:, j, :4] = noise**2 / (0.64 + noise**2)
    mse = (raw[:, 64:] - mean).square()
    energy = (mse / var).sum(1)
    ls = (raw[:, :64].var(1, correction=0) + 0.01).log() / 2
    if receiver_arrays:
        return (
            packed(energy, ls),
            (raw[:, 64:] - mean).transpose(1, 2),
            var.transpose(1, 2),
        )
    return packed(energy, ls), mse[:, :, 4].mean().item(), var[:, :, 4].mean().item()


@torch.no_grad()
def run():
    rows = []
    norm = []
    for lag in (4, 8, 16):
        for noise in (0.04, 0.4):
            source = {}
            for arm in ("endpoint", "history"):
                for init in ("fresh", "random"):
                    model, _ = parent(arm, 2025, init=init)
                    source[arm, init] = model, calibration(arm, 2025, init)
            hold, ids = records(678900, 192, lag, noise, "clean")
            oracle_ref = {
                arm: reference(oracle(hold, ids, lag, noise, arm == "endpoint")[0])
                for arm in ("endpoint", "history")
            }
            output = {}
            for edit in ("clean", "propagated", "delay", "weak"):
                w, ids = records(680001, 96, lag, noise, edit)
                for arm in ("endpoint", "history"):
                    oz, om, ov = oracle(w, ids, lag, noise, arm == "endpoint")
                    evid = local(oz, oracle_ref[arm])
                    output[arm, "oracle", edit] = (evid[:, 4], pool(evid))
                    if edit == "clean":
                        norm.append((lag, noise, arm, "oracle", om, ov, float("nan")))
                    for init in ("fresh", "random"):
                        m, ref = source[arm, init]
                        z, mu, f = diagnostic(m, w)
                        ix = torch.arange(len(w), device=w.device)
                        for cname, cal in [(init, ref)] + (
                            [
                                (
                                    "trained_with_initial_calibration",
                                    source[arm, "random"][1],
                                )
                            ]
                            if init == "fresh"
                            else []
                        ):
                            evid = local(z, cal)
                            output[arm, cname, edit] = (
                                evid[np.arange(len(w)), ids[:, 4].cpu().numpy()],
                                pool(evid),
                            )
                        if edit == "clean":
                            error = w[ix, 64:, ids[:, 4]] - mu[ix, ids[:, 4]]
                            p = f[7][ix, ids[:, 4]]
                            var = f[8][ix, ids[:, 4], None] * torch.linalg.inv(
                                p
                            ).diagonal(dim1=-2, dim2=-1)
                            a = visible_weights(f[3], m.lag_bias, f[4])[
                                ix, ids[:, 4], (0, 4, 8, 16).index(lag)
                            ]
                            norm.append(
                                (
                                    lag,
                                    noise,
                                    arm,
                                    init,
                                    error.square().mean().item(),
                                    var.mean().item(),
                                    a.mean().item(),
                                )
                            )
            for arm, method in sorted(set((a, b) for a, b, _ in output)):
                for pos, neg in [
                    ("weak", "clean"),
                    ("delay", "clean"),
                    ("delay", "propagated"),
                    ("propagated", "clean"),
                ]:
                    for j, unit in enumerate(("receiver", "system")):
                        a, b = output[arm, method, pos][j], output[arm, method, neg][j]
                        rows.append(
                            (
                                lag,
                                noise,
                                arm,
                                method,
                                pos + "-" + neg,
                                unit,
                                len(a),
                                roc_auc_score(np.repeat([1, 0], len(a)), np.r_[a, b]),
                            )
                        )
    pd.DataFrame(
        rows, columns="lag noise arm model contrast unit records auc".split()
    ).to_csv(OUT / "probe.csv", index=False)
    pd.DataFrame(
        norm, columns="lag noise arm model mse variance lag_mass".split()
    ).to_csv(OUT / "probe_normal.csv", index=False)


if __name__ == "__main__":
    run()
