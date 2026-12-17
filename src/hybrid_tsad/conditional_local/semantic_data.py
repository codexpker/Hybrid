"""Sampling and endpoint semantics. Metadata never enters the detector."""

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class Batch:
    x: torch.Tensor
    normal_reference: torch.Tensor
    local_label: torch.Tensor
    observed: torch.Tensor
    edit_metadata: list


def sample(
    groups, rng, i, device="cuda", *, kind=None, strength=0.35, duration=8, count=4
):
    domain = i % 3 if kind is None else 2
    if domain < 2:
        records = groups[domain]
        rows = []
        for j in rng.integers(len(records), size=count):
            r = records[j]
            a = rng.integers(len(r) - 191)
            rows.append(r[a : a + 192].T)
        base = np.stack(rows).astype("float32")
    else:
        c = int(rng.choice([8, 25, 38, 51, 52, 79]))
        base = rng.normal(size=(count, c, 192)).astype("float32")
    edits = base.copy()
    labels = np.zeros_like(base)
    metadata = []
    for j, y in enumerate(base):
        rec, peer = rng.choice(len(y), 2, replace=False)
        sigma = max(0.01, float(np.diff(y[rec, :160]).std() / np.sqrt(2)))
        lag = int(rng.choice([4, 8, 16]))
        sign = (-1) ** j
        typ = kind or rng.choice(
            ["weak", "shift", "shape"] + (["early", "late"] if domain == 2 else [])
        )
        size = duration if kind or typ == "weak" else int(rng.choice([4, 8, 16, 32]))
        gain = strength if kind or typ == "weak" else float(rng.choice([0.5, 1, 2, 4]))
        end = 192 if typ != "recovery" else int(rng.integers(176, 192))
        sl = slice(end - size, end)
        if domain == 2:
            sigma = 0.4
            driver = rng.normal(size=224)
            y[peer] = driver[32:]
            noise = sigma * y[rec].copy()
            y[rec] = driver[32 - lag : 224 - lag] + noise
            edits[j] = y
        if typ in ("early", "late"):
            delta = 2 if typ == "early" else -2
            alt = driver[32 - lag + delta : 224 - lag + delta] + noise
            window = np.ones(size)
            edits[j, rec, sl] += window * (alt[sl] - y[rec, sl])
        elif typ == "shape":
            edits[j, rec, sl] += (
                sign * gain * sigma * np.cos(np.arange(size) * np.pi * 0.65)
            )
        else:
            edits[j, rec, sl] += sign * gain * sigma
        labels[j, rec, sl] = 1
        metadata.append(
            dict(
                domain=domain,
                receiver=int(rec),
                sender=int(peer) if domain == 2 else None,
                lag=lag if domain == 2 else None,
                kind=str(typ),
                direction=sign,
                start=end - size,
                end=end,
                sigma=sigma,
                strength=gain,
            )
        )
    # Include recovered controls in the N half without altering the counterfactual.
    controls = base.copy()
    past = np.zeros_like(base)
    if kind is None:
        for j in range(count):
            if rng.random() < 0.25:
                rec = metadata[j]["receiver"]
                controls[j, rec, -12:-4] += metadata[j]["sigma"] * (-1) ** j

                past[j, rec, -12:-4] = 1
                metadata[j]["recovered_control"] = True

    def tensor(a, b):
        return torch.as_tensor(np.concatenate([a, b]), device=device)

    x = tensor(controls, edits)
    return Batch(x, tensor(base, base), tensor(past, labels), x.isfinite(), metadata)
