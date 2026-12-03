"""Compare deployed scores and gradients on fixed QUERY endpoints at actual U/F weights."""

import json
import numpy as np
import pandas as pd
import torch
from .coherent_cache import extract, evaluate
from .operating_adapt import score
from .operating_state import COHERENT_OUT, SEEDS, parent
from .train import ROOT


def main(arm="coherent_full", destination=COHERENT_OUT):
    rows = []
    for seed in SEEDS:
        for inp in sorted((ROOT / "inputs").iterdir()):
            folder = destination / "banks" / inp.name / f"{arm}_{seed}_source"
            receipt = json.loads((folder / "receipt.json").read_text())
            m, sha = parent(arm, seed)
            assert sha == receipt["parent"]
            ident = receipt["input"]
            lo, hi = ident["panels"]["query"]
            ends = np.unique(np.linspace(lo, hi - 1, 3, dtype=int))
            numeric = np.load(inp / "numeric.npy", mmap_mode="r")
            x = torch.as_tensor(
                numeric[ends[:, None] - ident["origin"] + np.arange(-71, 1)],
                device="cuda",
            )
            cache = extract(m, x)
            with np.load(folder / "scores.npz") as bank:
                for mode, vector in {
                    "Z": [0.0]
                    * (44 if arm.startswith(("increment_", "envelope_")) else 36),
                    **receipt["weights"],
                }.items():
                    w = torch.tensor(
                        vector, device="cuda", dtype=x.dtype, requires_grad=True
                    )
                    mu, p, _, alpha, gain = m.physical(x, w)
                    r = x[:, 64:].mT - mu
                    q = (r[..., None, :] @ p @ r[..., None])[..., 0, 0]
                    direct = score(q, receipt["scale"])
                    cached = score(evaluate(cache, w), receipt["scale"])
                    archived = torch.as_tensor(
                        bank[mode + "_query"][ends - lo], device="cuda"
                    )
                    first = torch.autograd.grad(direct.sum(), w)[0]
                    second = torch.autograd.grad(cached.sum(), w)[0]

                    def relative(a, b):
                        return float(((a - b).abs() / (1 + a.abs())).max().detach())

                    changes = {}
                    if len(w) == 44:
                        with torch.no_grad():
                            held = w.detach().clone()
                            held[36:] = 0
                            mm, pp, _, aa, gg = m.physical(x, held)
                            ss = score(evaluate(cache, held), receipt["scale"])
                            changes = dict(
                                added_route_change=float((alpha - aa).abs().mean()),
                                added_gain_change=float((gain - gg).abs().mean()),
                                added_mean_change=float((mu - mm).abs().mean()),
                                added_logdet_change=float(
                                    (
                                        torch.linalg.slogdet(p).logabsdet
                                        - torch.linalg.slogdet(pp).logabsdet
                                    )
                                    .abs()
                                    .mean()
                                ),
                                added_score_change=float((direct - ss).abs().mean()),
                            )
                    rows.append(
                        dict(
                            task=inp.name,
                            seed=seed,
                            mode=mode,
                            windows=len(ends),
                            **changes,
                            score_error=relative(direct, cached),
                            bank_error=relative(direct, archived),
                            gradient_error=float(
                                (
                                    (first - second).abs().max()
                                    / (1 + first.abs().max())
                                ).detach()
                            ),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(destination / "endpoint_checks.csv", index=False)
    assert np.isfinite(df.iloc[:, -3:]).all().all()
    assert df.iloc[:, -3:].max().max() < 0.001, df.iloc[:, -3:].max()


if __name__ == "__main__":
    main()
