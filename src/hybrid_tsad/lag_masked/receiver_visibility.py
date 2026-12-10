"""Paired diagnosis of receiver masking and observed peer information."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch.nn import functional as F

from .model import N, P, W, evaluation_masks

ROOT = Path("results/lag_masked_receiver_visibility_v1")
BANKS = (
    ("sealed_warmup_discarded", 2026120500, 2026121500),
    ("same_process_repeat", 2026122100, 2026123100),
)
CELLS = ("C_original", "C_peer", "normal_original", "normal_peer")
COMPARISONS = (("delay", "propagated"), ("weak", "clean"), ("propagated", "clean"))


def receiver_mask(mask, receiver):
    output = torch.zeros_like(mask)
    output[:, receiver] = mask[:, receiver]
    return output


def direct_receiver(model, x, mask):
    """Reference prediction, retaining only the masked receiver in each call."""
    predictions = []
    for receiver in range(x.shape[-1]):
        first = model.view(x, receiver_mask(mask, receiver))[0][:, receiver]
        second = model.view(x, receiver_mask(~mask, receiver))[0][:, receiver]
        predictions.append(torch.where(mask[:, receiver, :, None], first, second))
    return torch.stack(predictions, dim=1)


def normal_view(x, hidden, permutation, lag, driver_sd, noise):
    """Symmetric Gaussian conditional means using only the in-window counterpart."""
    batch, _, channels = x.shape
    assert channels == 8 and hidden.shape == (batch, channels, N)
    inverse = permutation.argsort(-1)
    counter = (permutation + 4) % 8
    counterpart = inverse.gather(1, counter)
    driver = permutation < 4
    offset = torch.where(driver, lag, -lag)
    time = torch.arange(W, device=x.device)[None, None] + offset[..., None]
    in_window = (time >= 0) & (time < W)
    time = time.clamp(0, W - 1)
    visible = (~hidden).repeat_interleave(P, dim=-1)
    x_held = x.transpose(1, 2).masked_fill(~visible, 0)
    row = torch.arange(batch, device=x.device)[:, None, None]
    k = counterpart[..., None]
    allowed = in_window & visible[row, k, time]
    back = .8 * driver_sd**2 / (.8**2 * driver_sd**2 + noise**2)
    gain = torch.where(driver, back, .8)
    return (gain[..., None] * x_held[row, k, time] * allowed).unflatten(-1, (N, P))


def normal_predictions(x, mask, perm, lag, driver_sd, noise):
    common = torch.where(mask[..., None],
                         normal_view(x, mask, perm, lag, driver_sd, noise),
                         normal_view(x, ~mask, perm, lag, driver_sd, noise))
    outputs = []
    for receiver in range(x.shape[-1]):
        first = normal_view(x, receiver_mask(mask, receiver), perm, lag, driver_sd, noise)[:, receiver]
        second = normal_view(x, receiver_mask(~mask, receiver), perm, lag, driver_sd, noise)[:, receiver]
        outputs.append(torch.where(mask[:, receiver, :, None], first, second))
    return common, torch.stack(outputs, dim=1)


def normal_permutation(seed, lag, noise):
    """Recover all four pairs and verify the unchanged generator clean samples."""
    from ..native_fraction.receiver_probe import generate

    rng = np.random.default_rng(seed)
    driver = rng.normal(size=(384, 4))
    error = rng.normal(size=(384, 4)) * noise
    permutation = rng.permutation(8)
    expected = np.column_stack([driver, .8 * np.roll(driver, lag, axis=0) + error])
    original, sender, receiver = generate(seed, lag, noise, n=384)
    assert np.array_equal(original, expected[:, permutation].astype("float32"))
    assert permutation[sender] == 0 and permutation[receiver] == 4
    return permutation


def endpoint_visibility(masks, perm, lag):
    rows = torch.arange(len(perm), device=perm.device)
    sender = perm.eq(0).long().argmax(-1)
    receiver = perm.eq(4).long().argmax(-1)
    count = torch.stack([m[sender, (W - 1 - lag) // P] != m[receiver, -1] for m in masks]).sum(0)
    return rows, receiver, count


def fixed_scores(model, x, recon):
    patches = x.transpose(1, 2).unflatten(-1, (N, P))
    original = model.encoder.patch_embedding(patches)
    predicted = model.encoder.patch_embedding(recon)
    cosine = F.cosine_similarity(original, predicted, dim=-1, eps=1e-8)
    local = (patches - recon).abs() + (1 - cosine)[..., None]
    return local[:, :, -1, -1], (patches - recon).square().mean((1, 2, 3))


@torch.inference_mode()
def evaluate(model, x, perm, lag, driver_sd, noise):
    masks = evaluation_masks(x.shape[-1], x.device)
    row, receiver, count = endpoint_visibility(masks, perm, lag)
    results = []
    for mask in masks:
        m = mask[None].expand(len(x), -1, -1)
        ordinary = model(x, m, loss=False)
        predictions = (ordinary["reconstruction"], direct_receiver(model, x, m),
                       *normal_predictions(x, m, perm, lag, driver_sd, noise))
        local, mse = zip(*(fixed_scores(model, x, y) for y in predictions), strict=True)
        assert torch.equal(local[0], ordinary["local"][:, :, -1, -1])
        results.append(torch.stack([torch.stack([a.mean(1), a[row, receiver], b], -1)
                                    for a, b in zip(local, mse, strict=True)]))
    return torch.stack(results).mean(0).cpu().numpy(), count.cpu().numpy()


def mechanism_banks(bank_set=BANKS):
    from ..native_fraction.operating_probe import regime
    from ..native_fraction.receiver_probe import generate

    for bank, first, platform in bank_set:
        for lag in (4, 8, 16):
            for noise in (.04, .4):
                seeds = range(first, first + 96)
                perm = np.stack([normal_permutation(seed, lag, noise) for seed in seeds])
                edits = {edit: np.stack([generate(seed, lag, noise, edit, n=384)[0][-W:]
                                         for seed in seeds])
                         for edit in ("clean", "propagated", "delay", "weak")}
                yield bank, "pulse", lag, noise, 1., perm, edits
        edits, receivers, perm = regime(platform, 96, identities=True)
        assert torch.equal(perm.eq(4).long().argmax(-1), receivers)
        unchanged, old_receivers = regime(platform, 96)
        assert torch.equal(receivers, old_receivers)
        assert all(torch.equal(x, unchanged[k]) for k, x in edits.items())
        yield bank, "platform", 8, .1, .5, perm.cpu().numpy(), edits


def paired_auc(pos, neg, indices):
    count = len(pos)
    values = np.concatenate([pos[indices], neg[indices]], axis=-1)
    ranks = rankdata(values, axis=-1)
    return (ranks[..., :count].sum(-1) - count * (count + 1) / 2) / count**2


def quantiles(samples):
    return np.quantile(samples, [.025, .975], axis=0).T


def analyze(records):
    rng = np.random.default_rng(2026121009)
    bank_boot = {name: rng.integers(96, size=(2000, 96)) for name, _, _ in BANKS}
    rows, gate_data = [], []
    features = ["system", "receiver", "mse"]
    for (bank, scenario, lag, noise), group in records.groupby(["bank", "scenario", "lag", "noise"]):
        panels = [("all", group),
                  ("0–2 visible masks", group[group.visible_masks.le(2)]),
                  ("3–5 visible masks", group[group.visible_masks.ge(3)])]
        comparisons = COMPARISONS if scenario == "pulse" else (("violation", "propagated"), ("propagated", "clean"))
        for stratum, subset in panels:
            if subset.empty:
                continue
            wide = subset.pivot(index="record", columns=["cell", "edit"], values=features)
            n = len(wide)
            # The same generating seeds recur across lag/noise. Use the same
            # resampled record indices in all six full pulse strata of a bank.
            boot = bank_boot[bank] if scenario == "pulse" and stratum == "all" else rng.integers(n, size=(2000, n))
            original = np.arange(n)
            for pos, neg in comparisons:
                stats = {}
                for cell in CELLS:
                    row = dict(bank=bank, scenario=scenario, lag=lag, noise=noise, stratum=stratum,
                               records=n, cell=cell, comparison=f"{pos}-{neg}")
                    errors = wide["mse", cell, "clean"].to_numpy()
                    row["clean_mse"] = errors.mean()
                    row["clean_mse_lo"], row["clean_mse_hi"] = quantiles(errors[boot].mean(1))
                    for value in ("system", "receiver"):
                        a, b = (wide[value, cell, name].to_numpy() for name in (pos, neg))
                        differences = a - b
                        stats[cell, value] = (paired_auc(a, b, original), paired_auc(a, b, boot), differences)
                        row[f"{value}_auc"], samples, _ = stats[cell, value]
                        row[f"{value}_auc_lo"], row[f"{value}_auc_hi"] = quantiles(samples)
                        row[f"{value}_pair_delta"] = differences.mean()
                        row[f"{value}_pair_lo"], row[f"{value}_pair_hi"] = quantiles(differences[boot].mean(1))
                    rows.append(row)
                if (scenario, stratum, pos, neg) != ("pulse", "all", "delay", "propagated"):
                    continue
                for predictor in ("normal", "C"):
                    left = stats[f"{predictor}_peer", "system"]
                    right = stats[f"{predictor}_original", "system"]
                    error = (wide["mse", f"{predictor}_original", "clean"] -
                             wide["mse", f"{predictor}_peer", "clean"]).to_numpy()
                    delta = left[2] - right[2]
                    gate_data.append((bank, predictor, left[0] - right[0], left[1] - right[1],
                                      delta.mean(), delta[boot].mean(1), error.mean(), error[boot].mean(1),
                                      lag, noise))
    summary, strata = [], []
    for bank, _, _ in BANKS:
        for predictor in ("normal", "C"):
            parts = [r for r in gate_data if r[:2] == (bank, predictor)]
            assert len(parts) == 6
            row = dict(bank=bank, predictor=predictor, positive_auc_strata=sum(r[2] > 0 for r in parts))
            for col, name in ((2, "system_auc_gain"), (4, "paired_margin_gain"), (6, "mse_reduction")):
                row[name] = float(np.mean([r[col] for r in parts]))
                a, b = quantiles(np.mean([r[col + 1] for r in parts], axis=0))
                row[f"{name}_lo"], row[f"{name}_hi"] = float(a), float(b)
            summary.append(row)
            strata.extend(dict(bank=bank, predictor=predictor, lag=r[8], noise=r[9],
                               system_auc_gain=r[2], paired_margin_gain=r[4], mse_reduction=r[6]) for r in parts)
    normal = [row for row in summary if row["predictor"] == "normal"]
    enter = all(row["positive_auc_strata"] >= 4 and row["system_auc_gain_lo"] > 0 and
                row["paired_margin_gain"] > 0 and row["mse_reduction_lo"] > 0 for row in normal)
    return pd.DataFrame(rows), summary, pd.DataFrame(strata), enter


def run():
    from .data import digest, write
    from .engine import configure, load
    from .range_restoration import RUN

    configure(2025)
    checkpoint = RUN.checkpoint("C", "Z")
    model, _ = load(checkpoint)
    model.eval()
    root = ROOT / "diagnosis"
    root.mkdir(parents=True, exist_ok=True)
    records, banks = [], {}
    for bank, scenario, lag, noise, driver_sd, perm, edits in mechanism_banks():
        for edit, values in edits.items():
            x = torch.as_tensor(values, device="cuda")
            banks[f"{bank}/{scenario}/{lag}/{noise}/{edit}"] = hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
            for start in range(0, len(x), 16):
                a = x[start:start + 16]
                values, count = evaluate(model, a, torch.as_tensor(perm[start:start + len(a)], device=x.device),
                                         lag, driver_sd, noise)
                for cell, found in zip(CELLS, values, strict=True):
                    records.extend(dict(bank=bank, scenario=scenario, lag=lag, noise=noise,
                        edit=edit, record=start + j, cell=cell, visible_masks=int(count[j]),
                        system=float(v[0]), receiver=float(v[1]), mse=float(v[2]))
                        for j, v in enumerate(found))
    raw = pd.DataFrame(records)
    rows, gate, strata, enter = analyze(raw)
    raw.to_csv(root / "records.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    rows.to_csv(root / "strata.csv", index=False)
    strata.to_csv(root / "gate_strata.csv", index=False)
    pd.DataFrame(gate).to_csv(root / "gate.csv", index=False)
    write(root / "receipt.json", dict(checkpoint=digest(checkpoint), banks=banks, mask_pairs=5,
          records=len(raw), seed=2025, bootstrap_base_records=2000, enter=enter))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
