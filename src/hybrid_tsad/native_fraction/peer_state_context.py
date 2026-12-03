"""After sealing, compare physical level errors inside and outside sampled FIT coverage."""

import json
import sys
import numpy as np
import pandas as pd
import torch
from .peer_state_run import (
    OUT,
    ROOT,
    features,
    predictors,
    windows,
    source_flat,
    parent,
)
from .peer_state_collect import coverage, labels


@torch.no_grad()
def main(seed):
    paths = sorted((OUT / "banks").glob(f"*/peer_{seed}_source/receipt.json"))
    assert len(paths) == 30
    model, _ = parent("protected", seed, "source")
    rows = []
    for p in paths:
        j = json.loads(p.read_text())
        task = j["task"]
        a, b = j["input"]["panels"]["query"]
        relative, inside, _ = coverage(task)
        ends = a + relative
        lab = labels(task).astype(int)
        cs = np.r_[0, lab.cumsum()]
        panels = np.where(
            lab[ends].astype(bool),
            "event",
            np.where(cs[ends + 1] == cs[ends - 71], "clean72", "history overlap"),
        )
        data = torch.as_tensor(
            np.load(ROOT / "inputs" / task / "numeric.npy"), device="cuda"
        )
        summary = p.parent.parent / f"summary_{seed}_source" / "displacements.pt"
        state = {
            arm: torch.load(path, weights_only=True)
            for arm, path in (
                ("peer", p.parent / "displacements.pt"),
                ("summary", summary),
            )
        }
        flats = {arm: source_flat(arm, seed, "source") for arm in state}
        chunks = []
        for i in range(0, len(ends), 128):
            ix = ends[i : i + 128]
            f, raw = features(model, windows(data, ix - j["input"]["origin"]), True)
            for arm, weights in state.items():
                flat = flats[arm]
                for mode, w in weights.items():
                    _, r, _, s = predictors(f, raw, flat + w[10:], w[:10], arm)
                    for sensors, z in (
                        [("all", r), ("AIT201", r[:, 3:4])]
                        if task == "SWAT"
                        else [("all", r)]
                    ):
                        h = z.mean(-1)
                        chunks.append(
                            pd.DataFrame(
                                dict(
                                    mode=mode,
                                    arm=arm,
                                    sensors=sensors,
                                    group=panels[i : i + len(ix)],
                                    coverage=np.where(
                                        inside[i : i + len(ix)], "inside", "outside"
                                    ),
                                    level_mae=h.abs().mean(-1).cpu().numpy(),
                                    level_mse=h.square().mean(-1).cpu().numpy(),
                                    response_mse=z.var(-1, correction=0)
                                    .mean(-1)
                                    .cpu()
                                    .numpy(),
                                    system_nll=s.cpu().numpy(),
                                )
                            )
                        )
        t = pd.concat(chunks)
        g = t.groupby(["mode", "arm", "sensors", "group", "coverage"])
        rows.append(
            g.mean().assign(points=g.size()).reset_index().assign(task=task, seed=seed)
        )
    pd.concat(rows, ignore_index=True).to_csv(
        OUT / f"context_{seed}.csv.gz", index=False
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
