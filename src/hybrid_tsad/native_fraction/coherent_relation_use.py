"""Separate identification of a true sender from its use on the sealed delay records."""

import torch
import pandas as pd
from .anchored_probe import records
from .coherent_state import mapping
from .operating_state import parent, SEEDS, COHERENT_OUT
from .response_state import ResponseState
from .receiver_model import LAGS


@torch.no_grad()
def run(arms=("coherent_full", "coherent_forced"), destination=COHERENT_OUT):
    rows = []
    for seed in SEEDS:
        for arm in arms:
            m, _ = parent(arm, seed)
            for lag in (4, 8, 16):
                for noise in (0.04, 0.4):
                    for view in ("clean", "propagated", "delay"):
                        x, ids = records(680001, 96, lag, noise, view)
                        f, *_ = m.components(x)
                        # Finish the model calculation before reading the generator identities.
                        if arm.startswith("increment_"):
                            from .increment_model import unpack

                            _, _, _, alpha, all_gains = unpack(f, m.vector())
                            gain = all_gains[..., LAGS.index(lag)]
                        else:
                            _, _, _, alpha, gain = mapping(
                                f, m.state_update, m.response_update
                            )
                        edges = ResponseState.components(m, x, diagnostics=True)[-1]
                        b = torch.arange(len(x), device=x.device)
                        rc = ids[:, 4]
                        i = LAGS.index(lag)
                        hit = edges[i][0][b, rc, 0] == ids[:, 0]
                        weight = hit * alpha[b, rc, i]
                        rows.append(
                            dict(
                                seed=seed,
                                arm=arm,
                                lag=lag,
                                noise=noise,
                                view=view,
                                records=len(x),
                                correct_sender=float(hit.float().mean()),
                                eligible_correct=float(
                                    (f[5][b, rc, i] * hit).float().mean()
                                ),
                                correct_edge_mass=float(weight.mean()),
                                null_mass=float((1 - alpha[b, rc].sum(-1)).mean()),
                                abs_effective_gain=float(
                                    (weight * gain[b, rc]).abs().mean()
                                ),
                            )
                        )
    pd.DataFrame(rows).to_csv(destination / "relation_use.csv", index=False)


if __name__ == "__main__":
    run()
