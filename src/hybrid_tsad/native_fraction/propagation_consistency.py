"""Full-prediction risk checks and protected residual propagation. Immutable parent."""

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .structured_innovation import pack, evaluate, PARS
from .structured_fit import fitted
from .peer_state import features, predictors
from .protected_eval import parent
from .peer_state_run import source_flat, windows
from .train import ROOT, digest, write
from .joint_trajectory import SEEDS

OUT = Path("results/propagation_consistency")


@torch.no_grad()
def attribution(task, seed):
    dst = OUT / "attribution" / task / str(seed)
    if (dst / "receipt.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "inputs" / task / "identity.json").read_text())
    x = torch.tensor(np.load(ROOT / "inputs" / task / "numeric.npy"), device="cuda")
    net, sha = parent("protected", seed, "source")
    flat = source_flat("peer", seed, "source")
    w = fitted("adaptive", seed)
    ww = {}
    ww["analytic"] = w * 0
    ww["mean"] = torch.cat((w[:8], w[8:] * 0))
    ww["precision"] = torch.cat((w[:8] * 0, w[8:]))
    ww["complete"] = w
    out = {}
    error = 0.0
    tic = time.monotonic()
    a, b = cfg["panels"]["public"]
    qa, qb = cfg["panels"]["query"]
    for j in range(a, max(b, qb), 192):
        end = min(j + 192, max(b, qb))
        z = windows(x, np.arange(j, end) - cfg["origin"])
        base, raw = features(net, z, True)
        _, _, _, ref = predictors(base, raw, flat, z.new_zeros(10), "peer")
        old = pack(net, flat, z, no_edge=True)
        direct = evaluate(old, w * 0, "adaptive", "nll")
        error = max(error, (direct - ref).abs().max().item())
        assert torch.allclose(direct, ref, rtol=1e-4, atol=2e-4), error
        new = pack(net, flat, z)
        for name, f, p in [("exact_parent", old, w * 0)] + [
            (n, new, p) for n, p in ww.items()
        ]:
            for read in ("nll", "direction"):
                score = (
                    evaluate(f, p, "adaptive", "nll" if read == "nll" else "score")
                    .cpu()
                    .numpy()
                )
                if j < b:
                    out.setdefault(name + "_" + read + "_public", []).append(
                        score[: min(end, b) - j]
                    )
                if max(qa, j) < min(qb, end):
                    sl = slice(max(qa, j) - j, min(qb, end) - j)
                    out.setdefault(name + "_" + read + "_query", []).append(score[sl])
    np.savez_compressed(
        dst / "scores.npz", **{k: np.concatenate(v) for k, v in out.items()}
    )
    write(
        dst / "receipt.json",
        dict(
            task=task,
            seed=seed,
            init="source",
            input=cfg,
            parent=sha,
            bank=digest(dst / "scores.npz"),
            variant="readout_attribution",
            check=error,
            seconds=time.monotonic() - tic,
        ),
    )


@torch.no_grad()
def coherent_pack(net, flat, x, details=False, batched=True):
    """144-point footprint: 3 full archived predictors, then one deployment predictor."""
    assert x.shape[1] == 144
    vals = []
    if batched:
        joined = torch.cat([x[:, start : start + 72] for start in (0, 32, 64, 72)])
        allf, allraw = features(net, joined, True)
        sized = len(x)
    # Each prior forecast uses 64 actual past points and 8 forecast observations.
    # Fit on 16 ends, validate on a disjoint 8 ends. All end before current Y.
    for step, start in enumerate((0, 32, 64, 72)):
        z = x[:, start : start + 72]
        if batched:
            sl = slice(step * sized, (step + 1) * sized)
            f, raw = allf[sl], tuple(v[sl] for v in allraw)
        else:
            f, raw = features(net, z, True)
        _, err, _, _ = predictors(f, raw, flat, z.new_zeros(10), "peer")
        v = []
        for lag in (4, 8, 16):
            # A sender change relative to its own 8-point-earlier value.
            # No intercept, current receiver or generator identity enters.
            v.append((z[:, 64 - lag : 72 - lag] - z[:, 56 - lag : 64 - lag]).mT)
        vals.append((err, torch.stack(v, -2)))
    ef = torch.cat([vals[0][0], vals[1][0]], -1)
    vf = torch.cat([vals[0][1], vals[1][1]], -1)
    ev, vv = vals[2]
    n, c, _ = ef.shape
    cov = torch.einsum("bct,bdlt->bcdl", ef, vf) / 16
    var = vf.square().mean(-1)
    slope = (cov / (var[:, None] + 1e-5)).clamp(-4, 4)
    # Validation uses COMPLETE deployed residuals, with no fitted free intercept.
    mse = (
        ev.square().mean(-1)[..., None, None]
        - 2 * slope * torch.einsum("bct,bdlt->bcdl", ev, vv) / 8
        + slope.square() * vv.square().mean(-1)[:, None]
    )
    mse = mse.masked_fill(
        torch.eye(c, dtype=torch.bool, device=x.device)[None, :, :, None], torch.inf
    )
    best, ix = mse.flatten(2).min(-1)
    use = 8 * torch.log(
        (ev.square().mean(-1) + 1e-5) / (best.clamp_min(0) + 1e-5)
    ) > np.log(8) + 2 * np.log(3 * max(1, c - 1))
    gain = slope.flatten(2).gather(-1, ix[..., None])[..., 0] * use
    vcur = vals[3][1].flatten(1, 2)
    inp = vcur.gather(1, ix[..., None].expand(-1, -1, 8))
    delta = gain[..., None] * inp
    current = (f, raw)
    f = pack(net, flat, x[:, 72:], no_edge=True, parent_features=current)
    ctx, e, level, tx, dirs, ld, tau, prior, sd = f.split(
        (4, 8, 8, 8, 16, 1, 2, 2, 1), -1
    )
    # Parent physical direction, same mode multipliers, precision fitted to this residual.
    p = raw[4]
    r = torch.linalg.cholesky(((p + p.mT) / 2).double()).mT.float()
    change = (r @ delta[..., None])[..., 0]
    updated = torch.cat(
        (ctx, e - change, level * 0, change, dirs, ld, tau, prior, sd), -1
    )
    if details:
        return updated, dict(
            use=use,
            delta=delta,
            base=vals[3][0],
            gain=gain,
            validation=mse.flatten(2).gather(-1, ix[..., None])[..., 0],
            null=ev.square().mean(-1),
        )
    return updated


def source_train(seed):
    from .train import normal_groups

    dst = OUT / "models" / str(seed)
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "receipt.json").exists():
        return
    net, sha = parent("protected", seed, "source")
    flat = source_flat("peer", seed, "source")
    groups = normal_groups("source")
    tic = time.monotonic()
    banks = {}
    for role in ("fit", "select"):
        banks[role] = []
        for j, recs in enumerate(groups[role]):
            rng = np.random.default_rng(seed + 1009 * j if role == "fit" else 88201 + j)
            # Trimming72 starts makes every old72-window start valid for144.
            eligible = [r for r in recs if len(r) >= 144]
            cells = [
                (k, a, min(a + 256, len(r) - 143))
                for k, r in enumerate(eligible)
                for a in range(0, len(r) - 143, 256)
            ]
            count = max(3072, len(cells)) if role == "fit" else 64
            chunks = []
            order = np.resize(rng.permutation(len(cells)), count)
            for a in range(0, count, 32):
                xx = []
                for ix in order[a : a + 32]:
                    k, lo, hi = cells[ix]
                    st = int(rng.integers(lo, hi))
                    xx.append(eligible[k][st : st + 144])
                chunks.append(
                    coherent_pack(
                        net,
                        flat,
                        torch.tensor(np.stack(xx), device="cuda", dtype=torch.float32),
                    )
                )
            banks[role].append(torch.cat(chunks))
    w = torch.zeros(PARS, device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([w], lr=0.002)
    rng = np.random.default_rng(seed + 33)
    best = float("inf")
    curve = []
    for step in range(961):
        if step % 80 == 0:
            with torch.no_grad():
                vals = [
                    evaluate(f, w, "adaptive", "nll").mean().item()
                    for f in banks["select"]
                ]
                curve.append(
                    dict(
                        step=step,
                        select=vals,
                        fit=[
                            evaluate(f[:128], w, "adaptive", "nll").mean().item()
                            for f in banks["fit"]
                        ],
                    )
                )
                if np.mean(vals) < best:
                    best = np.mean(vals)
                    selected = step
                    torch.save(w.detach(), dst / "selected.pt")
        if step == 960:
            break
        opt.zero_grad()
        loss = sum(
            evaluate(f[rng.integers(len(f), size=16)], w, "adaptive", "nll").mean() / 2
            for f in banks["fit"]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w], 3, error_if_nonfinite=True)
        opt.step()
    write(
        dst / "receipt.json",
        dict(
            seed=seed,
            parent=sha,
            selected=selected,
            curve=curve,
            sha=digest(dst / "selected.pt"),
            seconds=time.monotonic() - tic,
        ),
    )


@torch.no_grad()
def probe(seed):
    from .receiver_probe import generate
    from .operating_probe import regime
    from sklearn.metrics import roc_auc_score

    net, _ = parent("protected", seed, "source")
    flat = source_flat("peer", seed, "source")
    w = torch.load(
        OUT / "models" / str(seed) / "selected.pt",
        weights_only=True,
        map_location="cuda",
    )
    rows = []
    for bank, start, ps in (
        ("archived", 680001, 721031),
        ("resampled", 848021, 948031),
        ("fresh", 1204064, 1240192),
    ):
        for lag, noise in [
            (lag_value, n) for lag_value in (4, 8, 16) for n in (0.04, 0.4)
        ] + [(8, 0.1)]:
            platform = noise == 0.1
            if platform:
                plat, rc = regime(ps, 96)
            vals = {}
            for view in (
                ("clean", "propagated", "violation")
                if platform
                else ("clean", "weak", "propagated", "delay")
            ):
                if platform:
                    x = plat[view][:, -144:]
                else:
                    rec = [generate(start + i, lag, noise, view) for i in range(96)]
                    x = torch.tensor(
                        np.stack([r[0][-144:] for r in rec]), device="cuda"
                    )
                    rc = torch.tensor([r[2] for r in rec], device="cuda")
                f = coherent_pack(net, flat, x)
                old = pack(net, flat, x[:, -72:], no_edge=True)
                for tag, ff, ww in (
                    ("candidate", f, w),
                    ("analytic", f, w * 0),
                    ("parent_readout", old, w * 0),
                ):
                    n, local, sys, *_ = evaluate(ff, ww, "adaptive", "details")
                    vals[tag, "system", view] = sys.cpu().numpy()
                    vals[tag, "local", view] = (
                        local[torch.arange(len(x), device="cuda"), rc].cpu().numpy()
                    )
                    vals[tag, "nll", view] = n.cpu().numpy()
            for pos, neg in (
                (("violation", "propagated"), ("propagated", "clean"))
                if platform
                else (("weak", "clean"), ("delay", "propagated"))
            ):
                for (tag, stat, view), v in vals.items():
                    if view != pos:
                        continue
                    b = vals[tag, stat, neg]
                    rows.append(
                        dict(
                            seed=seed,
                            bank=bank,
                            lag=lag,
                            noise=noise,
                            tag=tag,
                            stat=stat,
                            contrast=pos + "-" + neg,
                            auc=roc_auc_score(
                                np.r_[np.ones(96), np.zeros(96)], np.r_[v, b]
                            ),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "models" / str(seed) / "probe.csv", index=False)


@torch.no_grad()
def candidate_scores(task, seed):
    dst = OUT / "banks" / task / str(seed)
    if (dst / "receipt.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    tic = time.monotonic()
    cfg = json.loads((ROOT / "inputs" / task / "identity.json").read_text())
    x = torch.tensor(np.load(ROOT / "inputs" / task / "numeric.npy"), device="cuda")
    net, sha = parent("protected", seed, "source")
    flat = source_flat("peer", seed, "source")
    w = torch.load(
        OUT / "models" / str(seed) / "selected.pt",
        weights_only=True,
        map_location="cuda",
    )
    # Match the complete legal footprint and every reference on the exact same points.
    cfg["panels"] = {
        k: [max(a, cfg["origin"] + 143), b] for k, (a, b) in cfg["panels"].items()
    }
    out = {}
    for panel, (a, b) in cfg["panels"].items():
        if panel not in ("public", "query"):
            continue
        for j in range(a, b, 96):
            end = min(b, j + 96)
            ends = np.arange(j, end) - cfg["origin"]
            xx = x[
                torch.tensor(ends, device="cuda")[:, None]
                - torch.arange(143, -1, -1, device="cuda")
            ]
            f = coherent_pack(net, flat, xx)
            old = pack(net, flat, xx[:, -72:], no_edge=True)
            for tag, ff, ww in (
                ("candidate", f, w),
                ("analytic", f, w * 0),
                ("parent_readout", old, w * 0),
            ):
                for read in ("nll", "direction"):
                    ss = evaluate(
                        ff, ww, "adaptive", "nll" if read == "nll" else "score"
                    )
                    out.setdefault(tag + "_" + read + "_" + panel, []).append(
                        ss.cpu().numpy()
                    )
    np.savez_compressed(
        dst / "scores.npz", **{k: np.concatenate(v) for k, v in out.items()}
    )
    write(
        dst / "receipt.json",
        dict(
            task=task,
            seed=seed,
            variant="coherent_increment",
            input=cfg,
            parent=sha,
            bank=digest(dst / "scores.npz"),
            seconds=time.monotonic() - tic,
        ),
    )


def diagnostics(seed):
    from .train import normal_groups

    net, _ = parent("protected", seed, "source")
    flat = source_flat("peer", seed, "source")
    w = torch.load(
        OUT / "models" / str(seed) / "selected.pt",
        weights_only=True,
        map_location="cuda",
    )
    rows = []
    checks = []
    for role in ("fit", "select"):
        for domain, recs in zip(("TEP", "HAI"), normal_groups("source")[role]):
            examples = []
            for r in recs:
                if len(r) >= 144:
                    st = np.linspace(0, len(r) - 144, min(16, len(r) // 144), dtype=int)
                    examples.extend(r[a : a + 144] for a in st)
                if len(examples) >= 128:
                    break
            x = torch.tensor(
                np.stack(examples[:128]), dtype=torch.float32, device="cuda"
            )
            f, raw = coherent_pack(net, flat, x, True)
            for tag, ww in (("initial", w * 0), ("selected", w)):
                ctx, e, level, tx, dirs, ld, tau, prior, sd = f.split(
                    (4, 8, 8, 8, 16, 1, 2, 2, 1), -1
                )
                gain = 0.25 * torch.tanh((ctx * ww[4:8]).sum(-1))
                physical = raw["base"] - raw["delta"] * (1 + gain[..., None])
                ee, uu, dd, sc, pp, _ = evaluate(f, ww, "adaptive", "law")
                # P_parent is frozen; the learned rank-one precision is live.
                _, raw_current = features(net, x[:, -72:], True)
                invroot = torch.linalg.inv(
                    torch.linalg.cholesky(
                        ((raw_current[4] + raw_current[4].mT) / 2).double()
                    ).mT.float()
                )
                norm = (
                    invroot.square().sum((-1, -2))
                    - (dd / (1 + dd))
                    * (invroot @ uu[..., None])[..., 0].square().sum(-1)
                ) / 8
                predicted_var = norm * (pp.softmax(-1)[:, None] / sc).sum(-1)
                _, _, _, _, energy, posterior = evaluate(f, ww, "adaptive", "details")
                expected_energy = (energy * posterior).sum(-1) / 8

                for maskname, mask in (
                    ("all", torch.ones_like(raw["use"])),
                    ("accepted", raw["use"]),
                ):
                    if mask.sum() == 0:
                        continue
                    r = physical[mask]
                    mean = r.mean(-1)
                    rows.append(
                        dict(
                            seed=seed,
                            role=role,
                            domain=domain,
                            state=tag,
                            group=maskname,
                            n=int(mask.sum()),
                            accept=raw["use"].float().mean().item(),
                            level_mse=mean.square().mean().item(),
                            shape_mse=(r - mean[..., None]).square().mean().item(),
                            bias_p95=mean.abs().quantile(0.95).item(),
                            variance=r.var(-1, correction=0).mean().item(),
                            predicted_var=predicted_var[mask].mean().item(),
                            local_energy_per_dimension=expected_energy[mask]
                            .mean()
                            .item(),
                            null_mse=raw["null"][mask].mean().item(),
                            validation_mse=raw["validation"][mask].mean().item(),
                            gain_abs=gain[mask].abs().mean().item(),
                            nll=evaluate(f, ww, "adaptive", "nll").mean().item(),
                        )
                    )
                ww = ww.detach().requires_grad_(True)
                g = torch.autograd.grad(evaluate(f, ww, "adaptive", "nll").mean(), ww)[
                    0
                ].reshape(5, 4)
                for block, name in enumerate(
                    ("level_disabled", "response", "order", "shape", "precision")
                ):
                    rows.append(
                        dict(
                            seed=seed,
                            role=role,
                            domain=domain,
                            state=tag,
                            group="gradient",
                            block=name,
                            gradnorm=g[block].norm().item(),
                            parameters=ww.detach().reshape(5, 4)[block].tolist(),
                        )
                    )
            z = x.clone()
            z[:, -8:, 0] += 20
            h = coherent_pack(net, flat, z)
            others = torch.cat((f[:, :1, :4], f[:, :1, 12:]), -1)
            alter = torch.cat((h[:, :1, :4], h[:, :1, 12:]), -1)
            err = (others - alter).abs().max().item()
            assert err < 1e-5, err
            checks.append(
                dict(seed=seed, role=role, domain=domain, hidden_condition_error=err)
            )
    pd.DataFrame(rows).to_csv(OUT / "models" / str(seed) / "normal.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "models" / str(seed) / "checks.csv", index=False)


def original_diagnostics(seed):
    from .train import normal_groups

    net, _ = parent("protected", seed, "source")
    flat = source_flat("peer", seed, "source")
    oldw = fitted("adaptive", seed)
    rows = []
    for role in ("fit", "select"):
        for domain, recs in zip(("TEP", "HAI"), normal_groups("source")[role]):
            examples = []
            for r in recs:
                if len(r) >= 144:
                    examples.extend(
                        r[a : a + 72]
                        for a in np.linspace(
                            0, len(r) - 72, min(16, len(r) // 144), dtype=int
                        )
                    )
                if len(examples) >= 128:
                    break
            x = torch.tensor(
                np.stack(examples[:128]), dtype=torch.float32, device="cuda"
            )
            f, raw = pack(net, flat, x, details=True)
            ctx = f[..., :4]
            err = raw[4]
            R = raw[6]
            invR = torch.linalg.inv(R)
            bound = 0.5 / (
                (R @ torch.ones_like(err)[..., None])[..., 0].square().mean(-1).sqrt()
            )
            level_dir = invR @ f[..., 12:20, None]
            response = (invR @ f[..., 20:28, None])[..., 0]
            for tag, w in (("initial", oldw * 0), ("selected", oldw)):
                z = [(ctx * p).sum(-1) for p in w.reshape(5, 4)]
                level = 0.5 * z[0].tanh()
                gain = 0.25 * z[1].tanh()
                e = (
                    err
                    - level[..., None] * level_dir[..., 0]
                    - gain[..., None] * response
                )
                use = raw[3]
                bias = err.mean(-1)
                for group, mask in (("all", torch.ones_like(use)), ("accepted", use)):
                    if not mask.any():
                        continue
                    ee = e[mask]
                    b = bias[mask]
                    cap = bound[mask]
                    rows.append(
                        dict(
                            seed=seed,
                            domain=domain,
                            role=role,
                            state=tag,
                            group=group,
                            n=int(mask.sum()),
                            level_mse=ee.mean(-1).square().mean().item(),
                            shape_mse=(ee - ee.mean(-1, True)).square().mean().item(),
                            bias_over_cap_p95=(b.abs() / cap).quantile(0.95).item(),
                            bias_median=b.median().item(),
                            response_gain_abs=gain[mask].abs().mean().item(),
                            offset_fraction_abs=z[0].tanh()[mask].abs().mean().item(),
                            response_dc_abs=response.mean(-1)[mask].abs().mean().item(),
                            gain_level_reduction=(
                                err[mask].mean(-1).square()
                                - (err - gain[..., None] * response)[mask]
                                .mean(-1)
                                .square()
                            )
                            .mean()
                            .item(),
                            gain_shape_reduction=(
                                (err - err.mean(-1, True))[mask].square().mean()
                                - (
                                    (err - gain[..., None] * response)
                                    - (err - gain[..., None] * response).mean(-1, True)
                                )[mask]
                                .square()
                                .mean()
                            ).item(),
                        )
                    )
                v = w.detach().requires_grad_(True)
                g = torch.autograd.grad(evaluate(f, v, "adaptive", "nll").mean(), v)[
                    0
                ].reshape(5, 4)
                for k, name in enumerate(
                    ("level", "response", "order", "shape", "precision")
                ):
                    rows.append(
                        dict(
                            seed=seed,
                            domain=domain,
                            role=role,
                            state=tag,
                            group="gradient",
                            block=name,
                            gradnorm=g[k].norm().item(),
                            parameters=v.detach().reshape(5, 4)[k].tolist(),
                        )
                    )
    pd.DataFrame(rows).to_csv(
        OUT / "models" / str(seed) / "original_normal.csv", index=False
    )


@torch.no_grad()
def complete_tail(path):
    j = json.loads(path.read_text())
    cfg = j["input"]
    qa, qb = cfg["panels"]["query"]
    z = np.load(path.parent / "scores.npz")
    scores = {k: z[k] for k in z.files}
    z.close()
    missing = qb - qa - len(scores["exact_parent_nll_query"])
    if missing == 0:
        return
    assert missing > 0
    start = qb - missing
    net, _ = parent("protected", j["seed"], "source")
    flat = source_flat("peer", j["seed"], "source")
    data = torch.tensor(
        np.load(ROOT / "inputs" / j["task"] / "numeric.npy"), device="cuda"
    )
    x = windows(data, np.arange(start, qb) - cfg["origin"])
    old = pack(net, flat, x, no_edge=True)
    f = pack(net, flat, x)
    w = fitted("adaptive", j["seed"])
    states = [
        ("exact_parent", old, w * 0),
        ("analytic", f, w * 0),
        ("mean", f, torch.cat((w[:8], w[8:] * 0))),
        ("precision", f, torch.cat((w[:8] * 0, w[8:]))),
        ("complete", f, w),
    ]
    for name, ff, ww in states:
        for read in ("nll", "direction"):
            k = name + "_" + read + "_query"
            scores[k] = np.r_[
                scores[k],
                evaluate(ff, ww, "adaptive", "nll" if read == "nll" else "score")
                .cpu()
                .numpy(),
            ]
    np.savez_compressed(path.parent / "scores.npz", **scores)
    j["bank"] = digest(path.parent / "scores.npz")
    j["variant"] = "readout_attribution"
    write(path, j)


@torch.no_grad()
def platform_contributions(seed):
    from .operating_probe import regime

    n, _ = parent("protected", seed, "source")
    flat = source_flat("peer", seed, "source")
    w = torch.load(
        OUT / "models" / str(seed) / "selected.pt",
        weights_only=True,
        map_location="cuda",
    )
    rows = []
    for bank, start in (("archived", 721031), ("fresh", 1240192)):
        data, rc = regime(start, 96)
        for view in ("clean", "propagated", "violation"):
            x = data[view][:, -144:]
            f, raw = coherent_pack(n, flat, x, True)
            nn, local, score, aa, energy, post = evaluate(f, w, "adaptive", "details")
            gain = 0.25 * torch.tanh((f[..., :4] * w[4:8]).sum(-1))
            e = raw["base"] - raw["delta"] * (1 + gain[..., None])
            for i in range(len(x)):
                for c in range(x.size(-1)):
                    rows.append(
                        dict(
                            seed=seed,
                            bank=bank,
                            view=view,
                            record=i,
                            channel=c,
                            affected_receiver=bool(c == rc[i]),
                            mean_residual=e[i, c].mean().item(),
                            residual_rms=e[i, c].square().mean().sqrt().item(),
                            local_evidence=local[i, c].item(),
                            system_contribution=local[i, c].item() / x.size(-1),
                            system=score[i].item(),
                            accepted=bool(raw["use"][i, c]),
                            increment_rms=raw["delta"][i, c]
                            .square()
                            .mean()
                            .sqrt()
                            .item(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "models" / str(seed) / "platform.csv", index=False)


@torch.no_grad()
def numerical_check():
    from .receiver_probe import generate
    import math

    n, _ = parent("protected", 2025, "source")
    flat = source_flat("peer", 2025, "source")
    x = torch.tensor(generate(680001, 8, 0.04, "clean")[0][-144:][None], device="cuda")
    f, raw = coherent_pack(n, flat, x, True)
    w = torch.load(
        OUT / "models" / "2025" / "selected.pt", weights_only=True, map_location="cuda"
    )
    e, u, d, sc, pi, _ = evaluate(f, w, "adaptive", "law")
    _, current = features(n, x[:, -72:], True)
    root = torch.linalg.cholesky(((current[4] + current[4].mT) / 2).double()).mT
    ephys = torch.linalg.solve(root, e.double()[..., None])[..., 0]
    vals = []
    for k in range(2):
        pw = (
            torch.eye(8, device=x.device, dtype=torch.float64)
            + d.double()[..., None, None]
            * u.double()[..., None]
            * u.double()[..., None, :]
        ) * sc.double()[..., k, None, None]
        P = root.mT @ pw @ root
        q = (ephys[..., None, :] @ P @ ephys[..., None])[..., 0, 0]
        ld = torch.linalg.slogdet(P).logabsdet
        vals.append((-0.5 * (q - ld + 8 * math.log(2 * math.pi))).sum(-1))
    direct = -(torch.stack(vals, -1) + pi.double().log_softmax(-1)).logsumexp(-1) / (
        x.size(-1) * 8
    )
    impl = evaluate(f, w, "adaptive", "nll")
    err = (direct - impl).abs().max().item()
    assert err < 2e-5
    # Finite-difference physical residual Jacobian in time-major order.
    count = x.size(-1) * 8
    xx = x.expand(count + 1, -1, -1).clone()
    xx[1:, -8:] += (
        torch.eye(count, device=x.device).reshape(count, 8, x.size(-1)) * 0.01
    )
    ff, rr = coherent_pack(n, flat, xx, True)
    gain = 0.25 * torch.tanh((ff[..., :4] * w[4:8]).sum(-1))
    resid = (rr["base"] - rr["delta"] * (1 + gain[..., None])).mT.flatten(1)
    jac = ((resid[1:] - resid[:1]) / 0.01).mT
    upper = jac.triu(1).abs().max().item()
    diagonal = (jac.diag() - 1).abs().max().item()
    assert upper < 1e-3 and diagonal < 1e-3
    write(
        OUT / "density_check.json",
        dict(
            dense_nll_error=err,
            jacobian_upper_error=upper,
            jacobian_diagonal_error=diagonal,
            logabsdet=torch.linalg.slogdet(jac.double()).logabsdet.item(),
            finite_difference_step=0.01,
        ),
    )


def verify_parent_banks():
    rows = []
    for p in sorted(OUT.glob("attribution/*/*/receipt.json")):
        j = json.loads(p.read_text())
        old = (
            Path("results/protected_peer_state/banks")
            / j["task"]
            / ("peer_" + str(j["seed"]) + "_source")
        )
        cfg = json.loads((old / "receipt.json").read_text())
        with (
            np.load(p.parent / "scores.npz") as z,
            np.load(old / "scores.npz") as original,
        ):
            for panel, (a, b) in j["input"]["panels"].items():
                pa, pb = cfg["input"]["panels"][panel]
                x = z["exact_parent_nll_" + panel]
                y = original["Z_" + panel][a - pa : b - pa]
                e = np.abs(x - y)
                np.testing.assert_allclose(x, y, rtol=1e-4, atol=2e-4)
                rows.append(
                    dict(
                        task=j["task"],
                        seed=j["seed"],
                        panel=panel,
                        n=len(x),
                        absolute_max=float(e.max()),
                        relative_max=float((e / (1 + np.abs(y))).max()),
                        p99=float(np.quantile(e, 0.99)),
                        ref_abs_max=float(np.abs(y).max()),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "parent_equivalence.csv", index=False)


def reduce():
    from concurrent.futures import ProcessPoolExecutor
    from .revision_metrics import measure

    with ProcessPoolExecutor(8) as pool:
        while True:
            ps = sorted(OUT.glob("attribution/*/*/receipt.json"))
            for p in ps:
                complete_tail(p)
                j = json.loads(p.read_text())
                if "variant" not in j:
                    j["variant"] = "readout_attribution"
                    write(p, j)
            cs = sorted(OUT.glob("banks/*/*/receipt.json"))
            for p in cs:
                j = json.loads(p.read_text())
                path = p.parent / "scores.npz"
                with np.load(path) as bank:
                    if "previous_direction_public" in bank:
                        continue
                    scores = dict(bank)
                old = (
                    Path("results/structured_innovation/banks")
                    / j["task"]
                    / (str(j["seed"]) + "_source")
                )
                prev = json.loads((old / "receipt.json").read_text())
                with np.load(old / "scores.npz") as bank:
                    for panel, (a, b) in j["input"]["panels"].items():
                        if panel not in ("public", "query"):
                            continue
                        pa, pb = prev["input"]["panels"][panel]
                        assert pa <= a < b <= pb
                        scores["previous_direction_" + panel] = bank["Z_" + panel][
                            a - pa : b - pa
                        ]
                np.savez_compressed(path, **scores)
                j["bank"] = digest(path)
                write(p, j)
                metric = p.parent / "metrics.csv"
                if metric.exists():
                    metric.unlink()
            allps = ps + cs
            list(
                pool.map(
                    measure,
                    [p for p in allps if not (p.parent / "metrics.csv").exists()],
                )
            )
            print("metric banks", len(ps), len(cs), flush=True)
            if len(ps) == 90 and len(cs) == 90:
                break
            time.sleep(15)
    for paths, name in ((ps, "attribution"), (cs, "candidate")):
        pd.concat([pd.read_csv(p.parent / "metrics.csv") for p in paths]).to_csv(
            OUT / (name + "_entity.csv"), index=False
        )
    verify_parent_banks()
    identity = []
    for p in ps + cs:
        j = json.loads(p.read_text())
        identity.append(
            dict(
                task=j["task"],
                seed=j["seed"],
                stage=j["variant"],
                parent=j["parent"],
                input=j["input"]["numeric"],
                plan=j["input"]["plan"],
                bank=j["bank"],
                seconds=j["seconds"],
                parent_nll_error=j.get("check", np.nan),
            )
        )
    pd.DataFrame(identity).to_csv(OUT / "identities.csv", index=False)
    for tag, name in (
        ("probe", "mechanism_entity"),
        ("normal", "normal"),
        ("original_normal", "original_normal"),
        ("checks", "checks"),
        ("platform", "platform_contributions"),
    ):
        t = pd.concat(
            [pd.read_csv(p) for p in sorted(OUT.glob("models/*/" + tag + ".csv"))]
        )
        if "parameters" in t:
            import ast

            t["parameter_norm"] = t.parameters.map(
                lambda s: float(np.linalg.norm(ast.literal_eval(s)))
                if isinstance(s, str)
                else np.nan
            )
            t = t.drop(columns="parameters")
        t.to_csv(OUT / (name + ".csv"), index=False)
    manifest = []
    curve = []
    for p in sorted(OUT.glob("models/*/receipt.json")):
        j = json.loads(p.read_text())
        manifest.append({k: v for k, v in j.items() if k != "curve"})
        for r in j["curve"]:
            for n, name in enumerate(("TEP", "HAI")):
                curve.append(
                    dict(
                        seed=j["seed"],
                        domain=name,
                        step=r["step"],
                        FIT=r["fit"][n],
                        SELECT=r["select"][n],
                        selected=j["selected"],
                    )
                )
    pd.DataFrame(manifest).to_csv(OUT / "source_manifest.csv", index=False)
    pd.DataFrame(curve).to_csv(OUT / "curves.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "numerics":
        numerical_check()
    elif sys.argv[1] == "reduce":
        reduce()
    elif sys.argv[1] == "source":
        seed = int(sys.argv[2])
        source_train(seed)
        probe(seed)
        diagnostics(seed)
        original_diagnostics(seed)
        platform_contributions(seed)
    elif sys.argv[1] == "candidate":
        j = int(sys.argv[2])
        tasks = [
            (p.name, s) for p in sorted((ROOT / "inputs").iterdir()) for s in SEEDS
        ]
        for task, seed in tasks[j::4]:
            candidate_scores(task, seed)
    else:
        j = int(sys.argv[1])
        tasks = [
            (p.name, s) for p in sorted((ROOT / "inputs").iterdir()) for s in SEEDS
        ]
        for task, seed in tasks[j::4]:
            attribution(task, seed)
