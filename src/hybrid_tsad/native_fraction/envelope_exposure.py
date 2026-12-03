"""Evaluator-side endpoint and receiver attribution at the frozen source response radius."""

import json
import sys
import numpy as np
import pandas as pd
import torch
from .response_envelope import OUT, multiplier
from .detection_gap import PARENT
from .operating_state import parent, SEEDS
from .train import ROOT
from .measure import labels


@torch.no_grad()
def run(task, seed):
    folder = OUT / "exposure"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{task.name}_{seed}.csv"
    if out.exists():
        return
    m, _ = parent(PARENT, seed)
    cfg = json.loads(
        (OUT / "models" / f"envelope_full_{seed}" / "receipt.json").read_text()
    )
    lo, hi = json.loads((task / "identity.json").read_text())["panels"]["public"]
    origin = json.loads((task / "identity.json").read_text())["origin"]
    data = torch.from_numpy(np.load(task / "numeric.npy")).cuda()
    # Score-side grouping only. Labels do not enter the model or its radius.
    y = torch.as_tensor(
        np.asarray(labels(task.name)[lo:hi]).astype(bool), device="cuda"
    )
    accum = {}
    for i in range(lo, hi, 256):
        end = min(hi, i + 256)
        x = data[
            torch.arange(i, end, device="cuda")[:, None]
            - origin
            + torch.arange(-71, 1, device="cuda")
        ]
        mu, b, p, h, *_ = m.parts(x)
        p = p * (-h).exp()[..., None, None]
        dy = mu - b
        r = x[:, 64:].mT - b

        def q(v):
            return (v[..., None, :] @ p @ v[..., None])[..., 0, 0]

        t = multiplier(q(dy), cfg["radius_sq"])
        qo, qp, qc = q(r), q(r - dy), q(r - t[..., None] * dy)

        def top(v):
            return torch.zeros_like(v).scatter(
                -1, v.topk(int(np.ceil(np.sqrt(v.shape[1])))).indices, 1.0
            )

        old, peer, cap = map(top, (qo, qp, qc))
        fields = {
            "active": (t < 1).float(),
            "own_member": old,
            "peer_member": peer,
            "revised_member": cap,
            "enter": (1 - old) * peer,
            "leave": old * (1 - peer),
            "normal_mse_gain": (r.square() - (r - dy).square()).mean(-1),
            "old_minus_own_log_energy": (qp / 8).log1p() - (qo / 8).log1p(),
            "revised_minus_old_log_energy": (qc / 8).log1p() - (qp / 8).log1p(),
            "activated_on_old_top": (t < 1).float() * peer,
        }
        yy = y[i - lo : end - lo]
        for pos in (0, 1):
            mask = (yy == pos).float()[:, None]
            if pos not in accum:
                accum[pos] = {}
            sums = accum[pos]
            for k, v in fields.items():
                sums[k] = sums.get(k, 0) + (mask * v).sum(0, dtype=torch.float64)
            sums["n"] = sums.get("n", 0) + mask.sum()
    rows = []
    for pos, sums in accum.items():
        n = int(sums.pop("n"))
        for c in range(data.shape[-1]):
            rows.append(
                dict(
                    task=task.name,
                    seed=seed,
                    column=c,
                    system_event=pos,
                    n=n,
                    **{k: float(v[c]) / n if n else np.nan for k, v in sums.items()},
                )
            )
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    jobs = [(t, s) for t in sorted((ROOT / "inputs").iterdir()) for s in SEEDS]
    for t, s in jobs[int(sys.argv[1]) :: 4]:
        run(t, s)
