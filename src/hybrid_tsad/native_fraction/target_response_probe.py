"""Existing mechanism banks before and after adaptation, evaluated with fixed task weights."""

import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from .anchored_probe import records
from .operating_probe import regime
from .target_response import OUT, PARAMS, features, score, structure, prediction
from .protected_eval import parent
from .joint_trajectory import SEEDS


@torch.no_grad()
def main():
    rows = []
    invariance = []
    for seed in SEEDS:
        for init in ("source", "random"):
            m, _ = parent("protected", seed, init)
            candidates = []
            for path in sorted((OUT / "banks").glob(f"*/{seed}_{init}/receipt.json")):
                meta = json.loads(path.read_text())
                candidates.extend(
                    (meta["task"], mode, w) for mode, w in meta["weights"].items()
                )
            candidates.append(("source", "Z", [0] * PARAMS))
            ws = torch.as_tensor(
                [w for _, _, w in candidates], device="cuda", dtype=torch.float32
            )

            def all_scores(x):
                f = features(m, x)
                return torch.func.vmap(lambda w: score(f, w))(ws).cpu().numpy()

            hold, _ = records(680001, 16, 4, 0.04, "clean")
            other = hold.clone()
            other[:, :64, 0] += 1
            a, b = structure(m, hold), structure(m, other)

            def reference(part, w):
                return prediction(part, hold[:, 64:].mT, w)[0][:, 0]

            da = torch.func.vmap(lambda w: reference(a, w) - reference(b, w))(ws)
            for (task, mode, _), err in zip(
                candidates, da.abs().amax((1, 2)).cpu().tolist()
            ):
                invariance.append(
                    dict(task=task, mode=mode, init=init, seed=seed, max_shift=err)
                )
            assert da.abs().max() < 2e-4
            for bank, start, ps in (
                ("archived", 680001, 721031),
                ("new_draw", 848021, 948031),
            ):
                plat, _ = regime(ps, 96)
                settings = [
                    (lag, noise, 191, False)
                    for lag in (4, 8, 16)
                    for noise in (0.04, 0.4)
                ]
                for lag, noise, end, platform in settings + [
                    (8, 0.1, i, True) for i in (120, 191)
                ]:
                    arrays = {}
                    for v in (
                        ("clean", "propagated", "violation")
                        if platform
                        else ("clean", "propagated", "delay", "weak")
                    ):
                        x = (
                            plat[v][:, end - 71 : end + 1]
                            if platform
                            else records(start, 96, lag, noise, v)[0]
                        )
                        arrays[v] = all_scores(x)
                    for pos, neg in (
                        [("violation", "propagated"), ("propagated", "clean")]
                        if platform
                        else [("delay", "propagated"), ("weak", "clean")]
                    ):
                        x, y = arrays[pos], arrays[neg]
                        n = x.shape[1]
                        ranks = rankdata(
                            np.concatenate((x, y), axis=1), axis=1, method="average"
                        )
                        auc = (ranks[:, :n].sum(1) - n * (n + 1) / 2) / (n * n)
                        for (task, mode, _), v in zip(candidates, auc, strict=True):
                            rows.append(
                                dict(
                                    seed=seed,
                                    init=init,
                                    task=task,
                                    mode=mode,
                                    bank=bank,
                                    lag=lag,
                                    noise=noise,
                                    end=end,
                                    contrast=pos + "-" + neg,
                                    auc=v,
                                )
                            )
    assert len(list((OUT / "banks").glob("*/*/receipt.json"))) == 126
    pd.DataFrame(rows).to_csv(OUT / "mechanism_entity.csv.gz", index=False)
    pd.DataFrame(invariance).to_csv(OUT / "reference_check.csv", index=False)


if __name__ == "__main__":
    main()
