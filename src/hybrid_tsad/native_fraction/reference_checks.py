"""Independent normal regimes, fixed controlled edits, and archived normal extrapolations."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .reference_model import OUT, affine, parent, NormalReference
from .reference_score import features, local, pool, calibrated, score
from .revision_tail import groups
from .train import batches, W
from ..left_smd28_author import bindings


def record(seed, lag, noise, transition):
    rng = np.random.default_rng(seed)
    n = 160
    c = 12
    x = rng.normal(size=(n, c))
    # A smooth normal operating-level transition is part of both control and edited histories.
    level = 0.8 * np.tanh((np.arange(n) - 86) / 10) if transition else np.zeros(n)
    x += level[:, None]
    innovation = rng.normal(0, noise, n)

    def follow(driver, delay):
        return 0.8 * np.roll(driver, delay) + innovation

    x[:, 1] = follow(x[:, 0], lag)
    i = np.arange(n)
    pulse = 2 * np.exp(-(((i - (n - 5 - lag)) / 4) ** 2))
    propagated = x.copy()
    propagated[:, 0] += pulse
    propagated[:, 1] = follow(propagated[:, 0], lag)
    delay = propagated.copy()
    delay[:, 1] = x[:, 1] + 0.8 * np.roll(pulse, lag + 3)
    persistent = x.copy()
    persistent[70:, 1] += 6
    weak = x.copy()
    weak[-8:, 1] += 0.35 * noise
    return [a[-72:].astype("float32") for a in [x, propagated, delay, persistent, weak]]


@torch.no_grad()
def main():
    net, _ = parent("full", 2025)
    old, _ = parent("old", 2025)
    ref = calibrated("full", 2025, "source", "fresh")
    torch.manual_seed(2025)
    zero = NormalReference().cuda().eval()
    zero.bounds.copy_(net.bounds)
    zero.cuts.copy_(net.cuts)
    rows = []
    normal = []
    rng = np.random.default_rng(43900)

    def marginal(m, x):
        h, y = x.transpose(1, 2).split([64, 8], -1)
        mu, s, p, _ = m.distribution(h)
        sd = s * torch.linalg.inv(p).diagonal(dim1=-2, dim2=-1).clamp_min(1e-10).sqrt()
        return y - mu, sd

    standardized = []
    for _ in range(8):
        for x in batches(groups("source")["fit"], rng, 32):
            err, sd = marginal(net, x)
            standardized.extend((err / sd).abs().flatten().cpu().tolist())
    cutoff = np.quantile(standardized, 0.95)
    for lag in [4, 8, 16]:
        for noise in [0.04, 0.4]:
            for shift in [False, True]:
                records = [record(986310 + i, lag, noise, shift) for i in range(64)]
                for j, kind in enumerate(
                    ["clean", "propagated", "delay", "persistent", "weak"]
                ):
                    x = torch.tensor(np.stack([v[j] for v in records]), device="cuda")
                    f = features(net, x)
                    local_evidence = local(f, ref)
                    sys = pool(local_evidence)
                    err, sd = marginal(net, x)
                    if kind == "clean":
                        for label, m in [("initial", zero), ("trained", net)]:
                            e, s = marginal(m, x)
                            e = e[:, 1]
                            s = s[:, 1]
                            normal.append(
                                dict(
                                    lag=lag,
                                    noise=noise,
                                    transition=shift,
                                    model=label,
                                    mean_error=e.mean().item(),
                                    observed_sd=e.std().item(),
                                    predicted_sd=s.mean().item(),
                                    positive_fraction=(e > 0).float().mean().item(),
                                    receiver_coordinate_coverage=(
                                        (e.abs() / s) < cutoff
                                    )
                                    .float()
                                    .mean()
                                    .item(),
                                    standardized_bias_by_lead=",".join(
                                        str(a) for a in (e / s).mean(0).tolist()
                                    ),
                                    receiver_exceedance=(
                                        local_evidence[:, 1] > 1
                                    ).mean()
                                    if label == "trained"
                                    else None,
                                    system_exceedance=(sys > ref["system95"]).mean()
                                    if label == "trained"
                                    else None,
                                )
                            )
                    for i, (a, b) in enumerate(
                        zip(local_evidence[:, 1], sys, strict=True)
                    ):
                        rows.append(
                            dict(
                                record=986310 + i,
                                lag=lag,
                                noise=noise,
                                transition=shift,
                                edit=kind,
                                receiver=a,
                                system=b,
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "controlled_records.csv.gz", index=False)
    pd.DataFrame(normal).to_csv(OUT / "normal_regimes.csv", index=False)
    cf = []
    for key, g in df.groupby(["lag", "noise", "transition"]):
        for stat in ["receiver", "system"]:
            p = g.pivot(index="record", columns="edit", values=stat)
            for pos, neg in [
                ("delay", "propagated"),
                ("delay", "clean"),
                ("weak", "clean"),
                ("persistent", "clean"),
                ("propagated", "clean"),
            ]:
                cf.append(
                    dict(
                        zip(["lag", "noise", "transition"], key),
                        metric=stat,
                        positive=pos,
                        negative=neg,
                        auc=roc_auc_score(
                            np.repeat([1, 0], len(p)), np.r_[p[pos], p[neg]]
                        ),
                        delta=(p[pos] - p[neg]).mean(),
                    )
                )
    pd.DataFrame(cf).to_csv(OUT / "controlled_auc.csv", index=False)
    ex = []
    valid = []
    for role in ["fit", "select"]:
        data = groups("SMD")[role][0]
        for name, rec in zip(bindings(W), data, strict=True):
            x = next(
                batches(
                    [[rec]],
                    np.random.default_rng(207712 if role == "fit" else 207713),
                    64,
                )
            )
            h, y = x.transpose(1, 2).split([64, 8], -1)
            _, g, u, idx, b, low, hi, lev, risk, support = affine(h)
            errors = []
            for m in [old, net]:
                err, sd = marginal(m, x)
                errors.append(err.square().mean(-1).cpu().numpy())
            f = features(net, x)
            local_evidence = local(f, ref)
            valid.append(
                dict(
                    task=name,
                    role=role,
                    old_mse=errors[0].mean(),
                    new_mse=errors[1].mean(),
                    receiver_exceedance=(local_evidence > 1).mean(),
                    system_exceedance=(pool(local_evidence) > ref["system95"]).mean(),
                )
            )
            if name == "machine-2-1":
                for i in range(len(x)):
                    k = int(errors[0][i].argmax())
                    ex.append(
                        dict(
                            role=role,
                            row=i,
                            receiver=k,
                            sender=int(idx[i, k]),
                            slope=float(b[i, k]),
                            fit_min=float(low[i, k]),
                            fit_max=float(hi[i, k]),
                            validation_mse=float(risk[i, k]),
                            max_leverage=float(lev[i, k]),
                            prediction_variance=float(u[i, k]),
                            in_support=bool(support[i, k]),
                            new_gate=float(g[i, k]),
                            old_mse=float(errors[0][i, k]),
                            new_mse=float(errors[1][i, k]),
                        )
                    )
    pd.DataFrame(ex).to_csv(OUT / "extrapolation.csv", index=False)
    for dom in ["source", "PSM", "SWAT"]:
        for ix, x in enumerate(
            batches(groups(dom)["select"], np.random.default_rng(62285), 256)
        ):
            err, sd = marginal(net, x)
            local_evidence = local(features(net, x), ref)
            valid.append(
                dict(
                    task=dom + str(ix),
                    role="select",
                    new_mse=err.square().mean().item(),
                    receiver_exceedance=(local_evidence > 1).mean(),
                    system_exceedance=(pool(local_evidence) > ref["system95"]).mean(),
                    coordinate_coverage=((err / sd).abs() < cutoff)
                    .float()
                    .mean()
                    .item(),
                )
            )
    pd.DataFrame(valid).to_csv(OUT / "normal_real.csv", index=False)
    # Cached adapter gradient vs the same differentiable mean correction, central differences.
    f = features(net, x[:4], True).astype(float)
    w = np.random.default_rng(33011).normal(0, 0.03, (6, 2))
    s, grad = score(f, w, ref, True)
    for d in np.eye(12).reshape(12, 6, 2):
        numerical = (score(f, w + 1e-5 * d, ref) - score(f, w - 1e-5 * d, ref)) / 2e-5
        np.testing.assert_allclose(numerical, (grad * d).sum((1, 2)), atol=1e-6)
    np.testing.assert_allclose(
        score(f, np.zeros_like(w), ref), pool(local(f, ref)), atol=1e-8
    )
    from .reference_score import energy
    from .train import write

    xx = x[:4]
    hist, obs = xx.transpose(1, 2).split([64, 8], -1)
    mu, scale, precision, _ = net.distribution(hist)
    pred, gate, *_ = affine(hist)
    sender = gate * ((pred - pred.mean(-1, True)) / scale).tanh()
    own = ((hist[..., -8:] - hist[..., -8:].mean(-1, True)) / scale).tanh()
    design = torch.stack((sender - sender.mean(-1, True), own - own.mean(-1, True)), -1)
    gains = torch.as_tensor(np.tanh(f[..., 11:] @ w), device=xx.device, dtype=xx.dtype)
    correction = (design @ gains[..., None]).squeeze(-1)
    innovation = (obs - mu) / scale - correction
    direct = (
        (innovation[..., None, :] @ precision @ innovation[..., None])
        .squeeze(-1)
        .squeeze(-1)
        .cpu()
        .numpy()
    )
    cache = energy(f, w)[0]
    np.testing.assert_allclose(cache, direct, atol=1e-4, rtol=1e-4)
    write(
        OUT / "checks.json",
        dict(
            empirical_coordinate_cutoff=float(cutoff),
            cached_Q_error=float(np.max(np.abs(cache - direct))),
            largest_DC_change=float((correction * scale).mean(-1).abs().max()),
            gradient_coordinates=12,
        ),
    )
    print(
        "Passed zero update and all twelve score derivatives. Empirical standardized-error cutoff:",
        cutoff,
    )


if __name__ == "__main__":
    main()
