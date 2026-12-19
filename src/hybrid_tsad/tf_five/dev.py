"""Proxy diagnostics only. No thresholds and no selection."""

import time, sys
import torch
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from ..lag_masked.time_visibility.ledger import named
from ..tf_multiscale.readout import Replay
from .plan import ROOT, write, sha
from .model import Detector
from .banks import general, weak, timing


def metric(a, b, ap=False):
    x = np.r_[a.ravel(), b.ravel()]
    y = np.arange(len(x)) >= a.size
    w = np.where(y, 0.5 / b.size, 0.5 / a.size)
    return float(
        (average_precision_score if ap else roc_auc_score)(y, x, sample_weight=w)
    )


@torch.no_grad()
def run(key):
    t = time.time()
    _, parent, k = key.split("/")
    net = Detector(int(k), parent)
    graph = Replay(net, torch.randn(128, 8, 192, device="cuda"))
    ids = []

    def score(x):
        ids.append(sha(x.tobytes()))
        y = torch.as_tensor(np.ascontiguousarray(x.reshape(-1, 8, 192)), device="cuda")
        return (
            torch.cat([graph(b) for b in y.split(128)])
            .cpu()
            .numpy()
            .reshape(x.shape[:2])
        )

    v = score(general())
    phases = [metric(v[:3], v[i : i + 2], True) for i in (3, 5, 7)]
    out = dict(G=float(np.mean(phases)), phases=phases)
    for task, short in [("weak", "Wdev"), ("timing", "Tdev")]:
        items = []
        for i in range(6):
            x = weak("dev", i)[0] if task == "weak" else timing("dev", i, 0)[0]
            items.append({d: metric(*a) for d, a in named(score(x), task).items()})
        for d in items[0]:
            out[short + ("" if d == "both" else "_" + d)] = float(
                np.mean([a[d] for a in items])
            )
    write(
        ROOT / key / "done.json",
        dict(
            run=key,
            parent=parent,
            seed=int(k),
            results=out,
            banks=ids,
            elapsed=time.time() - t,
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1])
