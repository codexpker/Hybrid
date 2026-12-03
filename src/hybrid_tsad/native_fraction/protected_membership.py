"""Local background assignment on fixed, evenly spaced endpoints after weights are sealed."""

import math
import json
import numpy as np
import pandas as pd
import torch
from .joint_trajectory import SEEDS, EPS, LOG2PI
from .protected_eval import parent, OUT
from .train import ROOT
from .measure import labels


@torch.no_grad()
def main():
    report = []
    for inp in sorted((ROOT / "inputs").iterdir()):
        ident = json.loads((inp / "identity.json").read_text())
        raw = np.load(inp / "numeric.npy", mmap_mode="r")
        plan = np.unique(np.load(inp / "plan.npz")["u"])
        planned = plan[np.linspace(0, len(plan) - 1, min(512, len(plan)), dtype=int)]
        lo, hi = ident["panels"]["query"]
        ends = np.linspace(lo, hi - 1, min(2048, hi - lo), dtype=int)
        for seed in SEEDS:
            m, _ = parent("protected", seed, "source")
            for split, selected in [("planned_U", planned), ("QUERY", ends)]:
                values = []
                for start in range(0, len(selected), 128):
                    ii = selected[start : start + 128]
                    x = torch.tensor(
                        raw[(ii - ident["origin"])[:, None] + np.arange(-71, 1)],
                        device="cuda",
                    )
                    desc, q, ld, _, _ = m.raw(x)
                    logs, lp = m.noise(desc)
                    qc = q[..., None] * logs.exp()
                    normal = lp - 0.5 * (
                        qc - ld[..., None] - 8 * logs + 8 * LOG2PI
                    ).sum(1)
                    logterms = (
                        normal.double().log_softmax(-1)[:, None, :]
                        + qc.double() / 4
                        - 4 * math.log(2)
                        - math.log(x.shape[-1])
                    )
                    varlog = logterms.logsumexp(-1)
                    odds = varlog.logsumexp(-1)
                    responsibility = torch.sigmoid(-odds - math.log(EPS / (1 - EPS)))
                    alpha = varlog.softmax(-1)
                    values.append(
                        torch.stack(
                            [
                                odds / (8 * x.shape[-1]),
                                responsibility,
                                1 / alpha.square().sum(-1),
                                alpha.max(-1).values,
                                alpha.argmax(-1),
                            ],
                            -1,
                        )
                        .cpu()
                        .numpy()
                    )
                v = np.concatenate(values)
                mask = (
                    labels(inp.name)[selected]
                    if split == "QUERY"
                    else np.full(len(selected), -1)
                )
                for event in np.unique(mask):
                    a = v[mask == event]
                    top = np.bincount(a[:, -1].astype(int))
                    report.append(
                        dict(
                            task=inp.name,
                            seed=seed,
                            split=split,
                            event=int(event),
                            n=len(a),
                            score_median=np.median(a[:, 0]),
                            normal_posterior_mean=a[:, 1].mean(),
                            effective_receivers_median=np.median(a[:, 2]),
                            leading_mass_median=np.median(a[:, 3]),
                            most_frequent_leader=top.argmax(),
                            leader_frequency=top.max() / len(a),
                        )
                    )
    pd.DataFrame(report).to_csv(OUT / "membership.csv", index=False)


if __name__ == "__main__":
    main()
