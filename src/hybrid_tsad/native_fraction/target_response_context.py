"""Post-sealing conditional-information diagnostic; its linear regressions never score detection."""

import json
import sys
import time
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from .joint_trajectory import SEEDS
from .protected_eval import parent
from .target_response import OUT, PARAMS, structure, prediction
from .train import ROOT
from .measure import labels


def linear_diagnostic(train, target, y):
    center = train.mean(0)
    scale = train.std(0).clip(0.001)
    x = (train - center) / scale
    z = (target - center) / scale
    rhs = x.T @ (y - y.mean()) / len(x)
    coef = np.linalg.solve(x.T @ x / len(x) + 0.01 * np.eye(x.shape[1]), rhs)
    predicted = y.mean() + z @ coef
    nearest = cdist(z, x).min(1) / np.sqrt(x.shape[1])
    return predicted, nearest


def samples(data, ends, origin, c):
    x = data[(ends - origin)[:, None] + np.arange(-71, 1)]
    h = x[:, :64]
    mask = np.arange(x.shape[-1]) != c
    own = h[:, :, c]
    a = np.stack((own[:, -8:].mean(1) - own.mean(1), np.log1p(own.std(1))), -1)
    p = h[:, :, mask]
    return (
        x,
        np.c_[a, p.mean(1), p[:, -8:].mean(1) - p.mean(1)].astype(float),
        x[:, 64:, c].mean(1),
    )


def spread(ix, n):
    return ix[np.linspace(0, len(ix) - 1, min(n, len(ix)), dtype=int)]


def spaced(ix):
    picks = [ix[0]]
    for n in ix[1:]:
        if n - picks[-1] >= 72:
            picks.append(n)
    return np.asarray(picks)


@torch.no_grad()
def run(inp):
    task = inp.name
    c = 3 if task == "SWAT" else 0
    cfg = json.loads((inp / "identity.json").read_text())
    origin = cfg["origin"]
    data = np.load(inp / "numeric.npy", mmap_mode="r")
    lab = labels(task)
    a, b = cfg["panels"]["query"]
    q = np.arange(a, b, 72)
    with np.load(inp / "plan.npz") as plan:
        u = spaced(np.unique(plan["u"]))
    split = len(u) // 2
    tr = spread(u[:split], 512)
    va = spread(u[split:], 512)
    assert tr[-1] + 71 < va[0]
    # Descriptive alignment only. Both 64-point plateaus plus report history are label-clear.
    x = np.asarray(data[:, c], dtype=float)
    pref = np.r_[0, np.cumsum(x)]
    marks = np.arange(a + 144, b - 144, 8, dtype=int)
    sums = np.r_[0, np.cumsum(lab != 0)]
    marks = marks[sums[marks + 144] == sums[marks - 144]]
    assert len(marks)
    k = marks - origin
    change = (pref[k + 64] - 2 * pref[k] + pref[k - 64]) / 64
    edge = int(marks[np.argmax(abs(change))])
    local = np.arange(edge - 64, edge + 65)
    ends = np.unique(np.r_[tr, va, q, local])
    sel = {
        k: np.searchsorted(ends, v)
        for k, v in dict(
            train=tr,
            held_U=va,
            query=q,
            before=local[:64],
            after=local[-64:],
            trajectory=local,
        ).items()
    }
    # Stream structural features; avoid retaining an entire 72 x C history grid.
    profiles = []
    traces = []
    for seed in SEEDS:
        receipt = OUT / "banks" / task / f"{seed}_source" / "receipt.json"
        while not receipt.exists():
            time.sleep(3)
        j = json.loads(receipt.read_text())
        model, _ = parent("protected", seed, "source")
        w = {k: torch.tensor(v, device="cuda") for k, v in j["weights"].items()}
        w["Z"] = torch.zeros(PARAMS, device="cuda")
        chunks = {}
        for pos in range(0, len(ends), 128):
            x, peer, y = samples(data, ends[pos : pos + 128], origin, c)
            raw = torch.as_tensor(x, device="cuda")
            parts = structure(model, raw)
            vals = dict(peer=peer, level=y, state=parts[4][:, c, 1:].cpu().numpy())
            for mode, ww in w.items():
                base, mu = prediction(parts, raw[:, 64:].mT, ww)
                vals[mode] = mu[:, c].mean(-1).cpu().numpy()
                vals["base_" + mode] = base[:, c].mean(-1).cpu().numpy()
            for k, v in vals.items():
                chunks.setdefault(k, []).append(v)
        vals = {k: np.concatenate(v) for k, v in chunks.items()}
        y = vals["level"]
        it = sel["train"]
        for name, design in [
            ("own_centered", vals["peer"][:, :2]),
            ("permitted_peers", vals["peer"]),
            ("role_state", vals["state"]),
        ]:
            pred, distance = linear_diagnostic(design[it], design, y[it])
            vals["probe_" + name] = pred
            vals["distance_" + name] = distance
        lower, upper = y[sel["train"]].min(), y[sel["train"]].max()
        ref_dist = np.quantile(vals["distance_permitted_peers"][sel["held_U"]], 0.95)
        vals["constant"] = np.full_like(y, y[it].mean())
        for region, ix in sel.items():
            for name, pred in vals.items():
                if name in ("level", "peer", "state") or name.startswith("distance_"):
                    continue
                profiles.append(
                    dict(
                        task=task,
                        receiver=c,
                        seed=seed,
                        region=region,
                        method=name,
                        n=len(ix),
                        level_mean=y[ix].mean(),
                        level_min=y[ix].min(),
                        level_max=y[ix].max(),
                        prediction_mean=pred[ix].mean(),
                        MAE=np.mean(abs(pred[ix] - y[ix])),
                        MSE=np.mean((pred[ix] - y[ix]) ** 2),
                        outside_early_level=np.mean((y[ix] < lower) | (y[ix] > upper)),
                        peer_distance_median=np.median(
                            vals["distance_permitted_peers"][ix]
                        ),
                        beyond_held_U_p95=np.mean(
                            vals["distance_permitted_peers"][ix] > ref_dist
                        ),
                        transition_endpoint=edge,
                    )
                )
        itraj = sel["trajectory"]
        for i in itraj:
            traces.append(
                dict(
                    task=task,
                    receiver=c,
                    seed=seed,
                    offset=ends[i] - edge,
                    **{
                        k: float(vals[k][i]) for k in vals if k not in ("peer", "state")
                    },
                )
            )
    dest = OUT / "context" / task
    dest.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(profiles).to_csv(dest / "summary.csv", index=False)
    pd.DataFrame(traces).to_csv(dest / "trace.csv", index=False)


if __name__ == "__main__":
    shard, count = map(int, sys.argv[1:3])
    for task in sorted((ROOT / "inputs").iterdir())[shard::count]:
        run(task)
