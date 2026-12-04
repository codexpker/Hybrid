"""Label-side reduction and fixed-weight before/after mechanism checks."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from .structured_fit import OUT, records, regime
from .structured_innovation import pack, evaluate
from .peer_state_run import parent, source_flat
from .revision_metrics import measure


def collect():
    with ProcessPoolExecutor(max_workers=8) as pool:
        while True:
            ps = sorted((OUT / "banks").glob("*/*/receipt.json"))
            list(
                pool.map(
                    measure, [p for p in ps if not (p.parent / "metrics.csv").exists()]
                )
            )
            if len(ps) == 126:
                break
            time.sleep(6)
    frames = []
    identity = []
    for p in ps:
        j = json.loads(p.read_text())
        frames.append(pd.read_csv(p.parent / "metrics.csv"))
        identity.append(
            dict(
                task=j["task"],
                seed=j["seed"],
                init=j["init"],
                input=j["input"]["numeric"],
                plan=j["input"]["plan"],
                parent=j["parent"],
                state=j["source_sha"],
                scores=j["bank"],
                seconds=j["seconds"],
                prepare_seconds=j["prepare_seconds"],
            )
        )
    pd.concat(frames).to_csv(OUT / "entity.csv", index=False)
    pd.DataFrame(identity).to_csv(OUT / "identities.csv", index=False)
    models = []
    curves = []
    for p in sorted((OUT / "models").glob("*/receipt.json")):
        j = json.loads(p.read_text())
        base = {k: v for k, v in j.items() if k != "curve"}
        models.append(base)
        for v in j["curve"]:
            for i, name in enumerate(("TEP", "HAI")):
                curves.append(
                    dict(
                        **base,
                        domain=name,
                        step=v["step"],
                        FIT=v["fit"][i],
                        SELECT=v["select"][i],
                    )
                )
    pd.DataFrame(curves).to_csv(OUT / "curves.csv", index=False)
    pd.concat([pd.read_csv(p) for p in (OUT / "models").glob("*/core.csv")]).to_csv(
        OUT / "core.csv", index=False
    )


@torch.no_grad()
def probes(seed):
    rows = []
    for init in ("source", "random"):
        net, _ = parent("protected", seed, init)
        flat = source_flat("peer", seed, init)
        states = []
        for p in sorted((OUT / "banks").glob(f"*/{seed}_{init}/receipt.json")):
            j = json.loads(p.read_text())
            states.extend(
                (j["task"], k, w)
                for k, w in j["weights"].items()
                if k != "Z" or init == "random"
            )
        assert len(states) == (84 if init == "source" else 24), (len(states), init)
        ws = torch.tensor([v for _, _, v in states], device="cuda")
        for bank, start, ps in (
            ("archived", 680001, 721031),
            ("resampled", 848021, 948031),
        ):
            plat, rcp = regime(ps, 96)
            for lag, noise, end, platform in [
                (lag, n, 191, False) for lag in (4, 8, 16) for n in (0.04, 0.4)
            ] + [(8, 0.1, i, True) for i in (120, 191)]:
                vals = {}
                for view in (
                    ("clean", "propagated", "violation")
                    if platform
                    else ("clean", "propagated", "delay", "weak")
                ):
                    if platform:
                        x, rc = plat[view][:, end - 71 : end + 1], rcp
                    else:
                        x, ids = records(start, 96, lag, noise, view)
                        rc = ids[:, 4]
                    f = pack(net, flat, x)
                    i = torch.arange(len(x), device=x.device)

                    def local(w):
                        _, local_score, s, *_ = evaluate(f, w, "adaptive", "details")
                        return torch.stack([local_score[i, rc], s], -1)

                    vals[view] = (
                        torch.cat([torch.vmap(local)(part) for part in ws.split(12)])
                        .cpu()
                        .numpy()
                    )
                for pos, neg in (
                    (("violation", "propagated"), ("propagated", "clean"))
                    if platform
                    else (("weak", "clean"), ("delay", "propagated"))
                ):
                    a = vals[pos]
                    n = a.shape[1]
                    r = rankdata(np.concatenate([a, vals[neg]], 1), axis=1)
                    auc = (r[:, :n].sum(1) - n * (n + 1) / 2) / n**2
                    for (task, mode, _), (local, system) in zip(states, auc):
                        rows.append(
                            dict(
                                task=task,
                                seed=seed,
                                init=init,
                                mode=mode,
                                bank=bank,
                                lag=lag,
                                noise=noise,
                                end=end,
                                contrast=pos + "-" + neg,
                                local=local,
                                system=system,
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / f"adapt_probe_{seed}.csv.gz", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        probes(int(sys.argv[1]))
