"""Known propagation and duration-matched state counterexamples; never used in training."""

import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from .operating_state import OUT, SEEDS, parent
from .operating_adapt import calibration, score
from .anchored_probe import records
from .train import write


def regime(seed, count, *, identities=False):
    # Same receiver waveform, onset, support and energy; flip only its signed edit.
    # A driver edit is transmitted to its paired follower eight observations later.
    t = np.arange(192)
    envelope = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - 88) / 16, 0, 1))
    late = np.r_[np.zeros(8), envelope[:-8]]
    bank = {k: [] for k in ("clean", "propagated", "violation")}
    receiver = []
    permutations = []
    for i in range(count):
        rng = np.random.default_rng(seed + i)
        driver = rng.normal(0, 0.5, (192, 4))
        response = 0.8 * np.concatenate(
            [rng.normal(0, 0.5, (8, 4)), driver[:-8]]
        ) + rng.normal(0, 0.1, (192, 4))
        sign = rng.choice([-1, 1], size=4)
        baseline = np.column_stack([driver, response])
        kept = baseline + np.column_stack(
            [1.5 * envelope[:, None] * sign, 1.2 * late[:, None] * sign]
        )
        broken = kept.copy()
        broken[:, 4] -= 2.4 * late * sign[0]
        ep = kept[:, 4] - baseline[:, 4]
        eb = broken[:, 4] - baseline[:, 4]
        np.testing.assert_allclose(ep, -eb, atol=1e-12)
        np.testing.assert_allclose(
            ep[8:], 0.8 * (kept[:-8, 0] - driver[:-8, 0]), atol=1e-12
        )
        perm = rng.permutation(8)
        permutations.append(perm)
        receiver.append(int(np.flatnonzero(perm == 4)[0]))
        for k, x in zip(bank, [baseline, kept, broken]):
            bank[k].append(x[:, perm])
    result = (
        {
            k: torch.tensor(np.stack(v), dtype=torch.float32, device="cuda")
            for k, v in bank.items()
        },
        torch.tensor(receiver, device="cuda"),
    )

    return (
        (*result, torch.as_tensor(np.stack(permutations), device="cuda"))
        if identities
        else result
    )


@torch.no_grad()
def observe(m, scale, w, rc):
    f, d, v, p, o = m.components(w)
    c = m.coefficients(f)
    resp = (v * c[..., 1:, None]).sum(-2)
    if hasattr(m, "version"):
        mu, p, _, level, d, resp, _ = m.physical(w, diagnostics=True)
        c = level[..., None]
    y = w[:, 64:].transpose(1, 2)
    readings = [("deployed", d + c[..., :1] + resp), ("peer_off", d + c[..., :1])]
    if hasattr(m, "rolling"):
        readings.append(("without_dc", d + c[..., :1] + resp - resp.mean(-1, True)))
    for key, mu in readings:
        r = y - mu
        q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0].clamp_min(0)
        ix = torch.arange(len(w), device=w.device)
        yield (
            key,
            np.stack(
                [
                    ((q[ix, rc] / 8).log1p() / scale).cpu().numpy(),
                    score(q, scale).cpu().numpy(),
                    c[ix, rc, 0].cpu().numpy(),
                    y[ix, rc].mean(-1).cpu().numpy(),
                    resp[ix, rc].square().mean(-1).sqrt().cpu().numpy(),
                ],
                axis=1,
            ),
        )


def run(
    arms=("adaptive", "interval", "time", "fourier"),
    out=OUT,
    *,
    source_out=None,
    record_seed=680001,
    platform_seed=721031,
):
    out.mkdir(parents=True, exist_ok=True)
    source_out = out if source_out is None else source_out
    tic = time.monotonic()
    rows = []
    traces = []
    levels, level_id = regime(platform_seed, 96)
    for seed in SEEDS:
        for arm in arms:
            while not (
                source_out / "models" / f"{arm}_{seed}" / "receipt.json"
            ).exists():
                time.sleep(2)
            m, _ = parent(arm, seed)
            unit = calibration(arm, seed, "source")
            for label, lag, noise, t in [
                ("response", lag, noise, 191)
                for lag in (4, 8, 16)
                for noise in (0.04, 0.4)
            ] + [("state", 8, 0.1, t) for t in (120, 191)]:
                preds = {}
                for view in (
                    ["clean", "propagated", "delay", "weak"]
                    if label == "response"
                    else ["clean", "propagated", "violation"]
                ):
                    if label == "response":
                        w, ids = records(record_seed, 96, lag, noise, view)
                        rc = ids[:, 4]
                    else:
                        w = levels[view][:, t - 71 : t + 1]
                        rc = level_id
                    for read, obs in observe(m, unit, w, rc):
                        preds[view, read] = obs
                        traces.append(
                            pd.DataFrame(
                                dict(
                                    seed=seed,
                                    arm=arm,
                                    readout=read,
                                    bank=label,
                                    lag=lag,
                                    noise=noise,
                                    end=t,
                                    view=view,
                                    record=np.arange(96)
                                    + (680001 if label == "response" else 721031),
                                    local=obs[:, 0],
                                    system=obs[:, 1],
                                    reference=obs[:, 2],
                                    observed=obs[:, 3],
                                    response_rms=obs[:, 4],
                                )
                            )
                        )
                for pos, neg in (
                    [
                        ("delay", "propagated"),
                        ("delay", "clean"),
                        ("weak", "clean"),
                        ("propagated", "clean"),
                    ]
                    if label == "response"
                    else [
                        ("violation", "propagated"),
                        ("violation", "clean"),
                        ("propagated", "clean"),
                    ]
                ):
                    for read in (
                        ["deployed", "peer_off", "without_dc"]
                        if hasattr(m, "rolling")
                        else ["deployed", "peer_off"]
                    ):
                        for j, col in enumerate(("local", "system")):
                            a = preds[pos, read][:, j]
                            b = preds[neg, read][:, j]
                            rows.append(
                                dict(
                                    seed=seed,
                                    arm=arm,
                                    readout=read,
                                    bank=label,
                                    lag=lag,
                                    noise=noise,
                                    end=t,
                                    unit=col,
                                    contrast=pos + "-" + neg,
                                    auc=roc_auc_score(
                                        np.repeat([1, 0], 96), np.r_[a, b]
                                    ),
                                    paired_difference=float((a - b).mean()),
                                )
                            )
    pd.DataFrame(rows).to_csv(out / "probe.csv", index=False)
    pd.concat(traces, ignore_index=True).to_csv(
        out / "probe_records.csv.gz", index=False
    )
    write(
        out / "probe_cost.json",
        dict(elapsed_including_source_wait=time.monotonic() - tic),
    )


if __name__ == "__main__":
    run()
