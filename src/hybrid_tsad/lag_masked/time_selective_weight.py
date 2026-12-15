"""Window-local S reliability, independent of the training and evaluation data loaders."""

import sys
import json
import numpy as np
import torch
from .guided_model import statistics
from .model import evaluation_masks
from .innovation_model import Joint

COLS = [
    "self_fit",
    "cross_gain",
    "stability",
    "support",
    "past2",
    "own2",
    "joint2",
    "energy",
    "motion",
]
WEIGHTS = ["self_r", "cross_r", "view_r", "w"]


def features(m, x, masks):
    # Evaluate self innovations ONLY where the current and preceding point
    # are visible together. The predictor itself sees strictly earlier lags.
    y = x.mT
    own, joint, counts, powers, support, sizes = [], [], [], [], [], []
    c = y.size(1)
    for h in masks:
        h = h.expand(len(x), -1, -1)
        out = m(x, h, loss=False, diagnose=True)
        own.append(out["own"].flatten(-2))
        joint.append(out["reconstruction"].flatten(-2))
        for hide, view in zip((h, ~h), out["views"]):
            v = (~hide).repeat_interleave(16, -1)
            hist = view["past"].flatten(-2)
            u = v[:, :, 1:] & v[:, :, :-1]
            sizes.append(u.sum(-1))
            counts.append(((y[:, :, 1:] - hist[:, :, 1:]).square() * u).sum(-1))
            powers.append(((y[:, :, 1:].square() + 0.01) * u).sum(-1))
            _, _, n, _, _, ok = statistics((y - hist) * v, v, m.read.offset)
            support.append((n * ok).sum(-1) / (80 * (c - 1) * len(m.read.offset)))
    o, j = torch.stack(own), torch.stack(joint)
    # Across views the common truth cancels in centered residuals.
    vo = o.var(0, unbiased=False).mean(-1)
    vj = j.var(0, unbiased=False).mean(-1)
    den = y.square().mean(-1) + 0.01
    q = torch.stack(support).mean(0)
    past = sum(counts) / sum(powers)
    gain = (vo - vj) / (vo + vj + 1e-6)
    stab = -torch.log1p(vj / den) + q
    # Diagnostics after blind reconstruction, never used for weights.
    return (
        torch.stack(
            [
                (-torch.log1p(past)).mean(1),
                gain.mean(1),
                stab.mean(1),
                q.mean(1),
                (sum(counts) / sum(sizes)).mean(1),
                (y - o.mean(0)).square().mean((1, 2)),
                (y - j.mean(0)).square().mean((1, 2)),
                y.square().mean((1, 2)),
                y.diff(dim=-1).square().mean((1, 2)),
            ],
            1,
        ),
    )


def weight(a, fit):
    z = (a[:, :3] - np.asarray(fit["center"])) / np.asarray(fit["scale"])
    r = 1 / (1 + np.exp(-z.clip(-40, 40)))
    return np.column_stack((r, 0.2 + 0.8 * r.mean(1))).astype("float32")


@torch.no_grad()
def infer(path, fit, windows, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state.get("stage") != "S"
        or state["source"] != fit["teacher"]
        or state["model_type"] != "innovation_C"
        or state["seed"] != fit["seed"]
    ):
        raise ValueError("Use the matching frozen S and calibration")
    if (
        windows.ndim != 3
        or windows.shape[1] != 192
        or windows.shape[-1] < 2
        or not len(windows)
        or not np.isfinite(windows).all()
    ):
        raise ValueError("Expected finite [N,192,C] with at least two channels")
    m = Joint("C")
    m.load_state_dict(state["model"])
    m.to(device).eval()
    masks = evaluation_masks(windows.shape[-1], device)
    data = torch.as_tensor(windows, dtype=torch.float32)
    a = torch.cat(
        [features(m, v.to(device), masks)[0].cpu() for v in data.split(8)]
    ).numpy()
    return np.column_stack((a, weight(a, fit)))


if __name__ == "__main__":
    with open(sys.argv[2], encoding="utf8") as f:
        cfg = json.load(f)
    np.save(sys.argv[4], infer(sys.argv[1], cfg, np.load(sys.argv[3]), *sys.argv[5:]))
