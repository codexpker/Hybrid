"""Channel decomposition and independent ramp. No truth fields in the forward."""

import sys
import time
import torch
import numpy as np
import pandas as pd
from ..conditional_response.diagnostics import (
    samples,
    Score,
    finish,
    mechanism,
    holdout,
)
from ..conditional_local_events.events import background
from .train import ROOT, load
from .sampling import CONFIG, grid


@torch.no_grad()
def attribution(model, dest, start):
    score = Score(model, 8)

    def values(xs):
        return np.concatenate(
            [
                score(t.mT).cpu().numpy()
                for t in torch.as_tensor(np.stack(xs), device="cuda").split(score.batch)
            ]
        )

    data = list(samples(None, 2))
    scores = values([x for _, x, _ in data])
    df = []
    for sign in ("positive", "negative"):

        def select(kind):
            return [
                (s, m) for s, (k, _, m) in zip(scores, data) if k == kind + "_" + sign
            ]

        for i, ((a, meta), (b, _)) in enumerate(zip(select("alone"), select("joint"))):
            la, lb = a[1:].astype(float), b[1:].astype(float)
            mx = max(la.max(), lb.max())
            diff = np.exp(la - mx) - np.exp(lb - mx)
            d, r = meta["d"], meta["r"]
            gap = float(a[0] - b[0])
            calc = np.log(np.exp(la - mx).sum()) - np.log(np.exp(lb - mx).sum())
            assert abs(gap - calc) < 3e-6
            tie = abs(gap) <= 3e-6
            assert tie or np.sign(diff.sum()) == np.sign(gap)
            df.append(
                dict(
                    sign=sign,
                    position=i,
                    driver=diff[d],
                    receiver=diff[r],
                    others=np.delete(diff, [d, r]).sum(),
                    gap=gap,
                    tie=tie,
                    local=la[r] - lb[r],
                    alone=a[0],
                    joint=b[0],
                )
            )
    frame = pd.DataFrame(df)
    assert len(frame) == 512
    frame.to_csv(dest / "channels.csv", index=False)
    print(frame.groupby("sign")[["driver", "receiver", "others", "gap"]].mean())
    print(frame[frame.gap < -3e-6].groupby("sign").size())
    rng = np.random.default_rng(CONFIG["ramp"])
    rows = []
    for i in range(256):
        x, m = background(None, rng, 2)
        a = rng.uniform(2, 6)
        for s in [1, -1]:
            for cell, (z, *_) in zip("NJRD", grid(x, m, -23, s * a, 16)):
                rows.append((z, i, s, cell, m["r"]))
    pd.DataFrame(
        [
            dict(position=i, sign=s, cell=k, local=v[r + 1], system=v[0])
            for (_, i, s, k, r), v in zip(rows, values([a[0] for a in rows]))
        ]
    ).to_csv(dest / "ramp.csv", index=False)
    finish(dest, "ramp", start)
    finish(dest, "channels", start)


def run(arm):
    dest = ROOT / arm
    dest.mkdir(exist_ok=True)
    start = time.monotonic()
    model = load(arm)
    if not (dest / "channels.json").exists():
        attribution(model, dest, start)
    if arm in ("P", "TF"):
        return
    for job in (mechanism, holdout):
        if not (dest / (job.__name__ + ".json")).exists():
            torch.cuda.reset_peak_memory_stats()
            job(model, dest, time.monotonic(), "TF")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for arm in sys.argv[1:]:
        run(arm)
