"""Normal-only learnability experiment, separate from real-source transfer and selection."""

import numpy as np
import torch
import pandas as pd
from sklearn.metrics import roc_auc_score
from .reference_score import local, pool
from .receiver_model import OUT, ReceiverModel, parent
from .reference_model import initialize
from .receiver_score import extract, params, stats, calibrate
from .train import batches, write
from .revision_tail import groups, reference


def generate(seed, lag, noise, edit="clean", n=192):
    rng = np.random.default_rng(seed)
    drivers = rng.normal(size=(n, 4))
    innovation = rng.normal(size=(n, 4)) * noise
    x = np.column_stack([drivers, 0.8 * np.roll(drivers, lag, axis=0) + innovation])
    t = np.arange(n)
    pulse = 2 * np.exp(-(((t - (n - 5 - lag)) / 4) ** 2))
    if edit in ("propagated", "delay"):
        x[:, 0] += pulse
        x[:, 4] += 0.8 * np.roll(pulse, lag + (3 if edit == "delay" else 0))
    if edit == "weak":
        x[-8:, 4] += 0.35 * noise
    perm = rng.permutation(8)
    return (
        x[:, perm].astype("float32"),
        int(np.where(perm == 0)[0][0]),
        int(np.where(perm == 4)[0][0]),
    )


def synthetic_groups():
    return {
        k: [
            [
                generate(start + i, (4, 8, 16)[i % 3], (0.04, 0.4)[i % 2], n=320)[0]
                for i in range(n)
            ]
        ]
        for k, start, n in [("fit", 678100, 96), ("select", 678300, 48)]
    }


@torch.no_grad()
def checks():
    x = next(batches(groups("source")["fit"], np.random.default_rng(68599), 8))
    out = []
    for variant in ("history", "endpoint"):
        m, sha = parent(variant, 2025)
        a = m.conditional(x)
        for c in [0, 3, x.shape[-1] - 1]:
            z = x.clone()
            z[:, 64:, c] += 100
            b = m.conditional(z)
            errors = [
                (a[k][:, c] - b[k][:, c]).abs().max().item() for k in (0, 1, 2, 4, 5)
            ]
            errors.append((a[3] - b[3]).abs().max().item())
            assert max(errors) == 0
            original = (x[:, 64:, c] - a[0][:, c]).abs().mean().item()
            changed = (z[:, 64:, c] - b[0][:, c]).abs().mean().item()
            assert changed > original
            out.append(
                dict(
                    variant=variant,
                    receiver=c,
                    max_change=max(errors),
                    before=original,
                    after=changed,
                )
            )
        # Check cached score and gradient against the *actual trained decoder*.
        from .receiver_score import rank

        f = extract(x, variant, 2025, "source", "fresh")
        w = params(variant, 2025, "source", "fresh")
        ref = calibrate(variant, 2025, "source", "fresh")
        scr, g = rank(f, w, ref)
        h, y = x.transpose(1, 2).split((64, 8), -1)
        mu, s, p = a[:3]
        r = (y - mu) / s
        q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0].cpu().numpy()
        np.testing.assert_allclose(q, stats(f, w)[..., 0], atol=2e-4, rtol=1e-4)
        d = np.random.default_rng(68599).normal(size=w.shape)
        d /= np.linalg.norm(d)
        derivative = (
            rank(f, w + 1e-5 * d, ref)[0] - rank(f, w - 1e-5 * d, ref)[0]
        ) / 2e-5
        np.testing.assert_allclose(derivative, (g * d).sum((1, 2)), atol=1e-4)
        from .receiver_score import grad

        with torch.enable_grad():
            fitted_grad = (
                torch.autograd.grad(m(x), m.mean_map.weight)[0].T.cpu().numpy()
            )
        cache_grad = grad(f, w, False)
        np.testing.assert_allclose(cache_grad, fitted_grad, atol=1e-5, rtol=1e-4)
        with torch.enable_grad():
            # Receiver-specific Jacobian, using a known normal record only for the check.
            vals, send, recv = generate(68501, 4, 0.04)
            example = torch.tensor(vals[-72:][None], device="cuda", requires_grad=True)
            forecast = m.conditional(example)[0][:, recv]
            jac = torch.autograd.grad(forecast.sum(), example)[0]
        own_grad = jac[:, 64:, recv].abs().max().item()
        peer_grad = jac[:, 64:].abs().sum().item()
        assert own_grad == 0 and (
            (variant == "history" and peer_grad == 0)
            or (variant == "endpoint" and peer_grad > 0)
        )
        out.append(
            dict(
                variant=variant,
                input_gradient_own=own_grad,
                input_gradient_peers=peer_grad,
                min_precision_eigenvalue=torch.linalg.eigvalsh(p).min().item(),
                cached_Q_max_error=float(np.max(np.abs(q - stats(f, w)[..., 0]))),
                max_decoder_gradient_error=float(
                    np.max(np.abs(cache_grad - fitted_grad))
                ),
            )
        )
    write(OUT / "isolation.json", out)
    net, _ = parent("endpoint", 2025)
    w = next(batches(groups("source")["select"], np.random.default_rng(311710), 16))
    net.zero_grad(set_to_none=True)
    with torch.enable_grad():
        loss = net(w)
        loss.backward()
    g = {
        k: torch.cat([par.grad.flatten() for par in getattr(net, k).parameters()])
        .norm()
        .item()
        for k in ("edge", "order", "mean_map", "noise", "context")
    }
    assert all(np.isfinite(value) and value > 0 for value in g.values())
    write(
        OUT / "learning_gradients.json",
        dict(normal_composite_loss=loss.item(), gradients=g),
    )
    net.zero_grad(set_to_none=True)


@torch.no_grad()
def run():
    rows = []
    paired = []
    for v in ("history", "endpoint"):
        for mode in ("initial", "synthetic", "source"):
            if mode == "initial":
                torch.manual_seed(2025)
                m = ReceiverModel(v).cuda()
                initialize(m, synthetic_groups()["fit"])
            else:
                m, _ = parent(v, 2025, mode)
            # Fit normal score units using disjoint normal records or actual legal source FIT.
            if mode == "source":
                ref = calibrate(v, 2025, "source", "fresh")

            def info(w):
                mu, s, p, order, att, ids = m.conditional(w)
                err = w[:, 64:].transpose(1, 2) - mu
                r = err / s
                q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0]
                z = (
                    torch.stack((q, q * 0, q * 0, q * 0, s[..., 0].log()), -1)
                    .cpu()
                    .numpy()
                )
                sd = (
                    s
                    * torch.linalg.inv(p).diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
                )
                return z, mu, sd, att

            if mode != "source":
                rng = np.random.default_rng(69251)
                ref = reference(
                    np.concatenate(
                        [
                            info(next(batches(synthetic_groups()["fit"], rng, 64)))[0]
                            for _ in range(8)
                        ]
                    )
                )
            for lag in (4, 8, 16):
                for noise in (0.04, 0.4):
                    ed = {}
                    for edit in ["clean", "propagated", "delay", "weak"]:
                        samples = [
                            generate(680001 + i, lag, noise, edit) for i in range(96)
                        ]
                        w = torch.tensor(
                            np.stack([s[0][-72:] for s in samples]), device="cuda"
                        )
                        recv = [s[2] for s in samples]
                        send = [s[1] for s in samples]
                        ix = np.arange(len(w))
                        z, mu, sd, att = info(w)
                        ell = local(z, ref)
                        ed[edit] = (ell[ix, recv], pool(ell))
                        if edit != "clean":
                            continue
                        visible = (
                            np.arange(64, 72) - lag < 64
                            if v == "history"
                            else np.ones(8, dtype=bool)
                        )
                        truth = w[ix, 64:, recv]
                        oracle = (
                            0.8
                            * w[ix, 64 - lag : 72 - lag, send]
                            * torch.tensor(visible, device=w.device)
                        )
                        theo = np.sqrt(noise**2 + 0.64 * (~visible))
                        err = truth - mu[ix, recv]
                        osd = sd[ix, recv]
                        rows.append(
                            dict(
                                v=v,
                                mode=mode,
                                lag=lag,
                                noise=noise,
                                weak_innovation_ratio=0.35,
                                oracle_rmse=(truth - oracle)
                                .square()
                                .mean()
                                .sqrt()
                                .item(),
                                oracle_expected_rmse=np.sqrt(np.mean(theo**2)),
                                oracle_marginal_sd=theo.mean(),
                                oracle_variance=np.mean(theo**2),
                                weak_over_oracle_sd_min=(0.35 * noise / theo).min(),
                                weak_over_oracle_sd_max=(0.35 * noise / theo).max(),
                                predicted_variance=osd.square().mean().item(),
                                observed_mse=err.square().mean().item(),
                                rmse=err.square().mean().sqrt().item(),
                                predicted_sd=osd.mean().item(),
                                mean_error=err.mean().item(),
                                coverage90=(err.abs() < 1.64485 * osd)
                                .float()
                                .mean()
                                .item(),
                                true_lag_attention=att[
                                    ix, recv, (0, 4, 8, 16).index(lag)
                                ]
                                .mean()
                                .item(),
                            )
                        )
                    for pos, neg in [
                        ("delay", "clean"),
                        ("delay", "propagated"),
                        ("weak", "clean"),
                    ]:
                        for j, t in enumerate(("receiver", "system")):
                            a, b = ed[pos][j], ed[neg][j]
                            paired.append(
                                dict(
                                    v=v,
                                    mode=mode,
                                    lag=lag,
                                    noise=noise,
                                    unit=t,
                                    comparison=pos + "-" + neg,
                                    auc=roc_auc_score(
                                        np.repeat([1, 0], len(a)), np.r_[a, b]
                                    ),
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "relation_normal.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "relation_auc.csv", index=False)
    checks()


@torch.no_grad()
def real_checks():
    from .train import W
    from ..left_smd28_author import bindings
    from .receiver_score import simple
    from .reference_model import parent as old_parent
    import json

    machines = list(bindings(W))
    results = []
    special = []
    changes = []
    for task in ["PSM", "SWAT", *machines]:
        domain = "SMD" if task in machines else task
        recordings = groups(domain)["select"][0]
        rec = recordings[machines.index(task)] if domain == "SMD" else recordings[0]
        x = next(batches([[rec]], np.random.default_rng(207713), 64))
        y = x[:, 64:].transpose(1, 2)
        for v, dom, init in [
            ("history", "source", "fresh"),
            ("endpoint", "source", "fresh"),
            ("endpoint", domain, "source"),
            ("endpoint", domain, "fresh"),
        ]:
            m, _ = parent(v, 2025, dom, init)
            mu, s, p, *_ = m.conditional(x)
            sd = s * torch.linalg.inv(p).diagonal(dim1=-2, dim2=-1).sqrt()
            err = y - mu
            results.append(
                dict(
                    task=task,
                    v=v,
                    domain=dom,
                    init=init,
                    mse=err.square().mean().item(),
                    variance=sd.square().mean().item(),
                    coordinate_coverage90=(err.abs() < 1.64485 * sd)
                    .float()
                    .mean()
                    .item(),
                )
            )
        net, _ = parent("endpoint", 2025)
        base, s, p, _, phi, d, limits, *_ = net.parts(x)
        mu = net.conditional(x)[0]
        f = extract(x, "endpoint", 2025, "source", "fresh")
        ref = calibrate("endpoint", 2025, "source", "fresh")
        orig = pool(local(stats(f, params("endpoint", 2025, "source", "fresh")), ref))
        bank = OUT / "banks" / task / "endpoint_2025_adapt" / "receipt.json"
        for name, w in json.loads(bank.read_text())["weights"].items():
            gains = (
                2 * (phi @ torch.tensor(w, dtype=phi.dtype, device=phi.device)).tanh()
            )
            z = d * gains[..., :1]
            dc = z.mean(-1, True)
            changed = base + s * (
                z - dc + (dc + gains[..., 1:]).clamp(limits[..., :1], limits[..., 1:])
            )
            sc = pool(local(stats(f, np.array(w)), ref))
            changes.append(
                dict(
                    task=task,
                    mode=name,
                    standardized_mean_rms=((changed - mu) / s)
                    .square()
                    .mean()
                    .sqrt()
                    .item(),
                    mean_absolute_score_change=np.mean(abs(sc - orig)),
                )
            )
    w = next(
        batches(
            [[groups("SMD")["fit"][0][machines.index("machine-2-1")]]],
            np.random.default_rng(207712),
            64,
        )
    )
    for v in ("archive", "history", "endpoint", "simple"):
        h, y = w.transpose(1, 2).split([64, 8], -1)
        if v == "archive":
            pred = old_parent("full", 2025)[0].distribution(h)[0]
        elif v == "simple":
            pred = simple("source")[0].normal_mean(h, h[..., -1:])
        else:
            pred = parent(v, 2025)[0].conditional(w)[0]
        mse = (pred - y).square().mean(-1)
        special.append(
            dict(
                model=v,
                normal_panel_mse=mse.mean().item(),
                failure_mse=mse[48, 5].item(),
            )
        )
    pd.DataFrame(results).to_csv(OUT / "normal_learning.csv", index=False)
    pd.DataFrame(special).to_csv(OUT / "known_failure.csv", index=False)
    pd.DataFrame(changes).to_csv(OUT / "decoder_change.csv", index=False)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["real"]:
        real_checks()
    else:
        run()
