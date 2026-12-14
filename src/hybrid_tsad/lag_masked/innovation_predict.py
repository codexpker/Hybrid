"""Independent inference on standardized W192 windows; no dataset or generator needed."""

import argparse
from pathlib import Path
import numpy as np
import torch
from .guided_score import score, system, constants, context
from .model import evaluation_masks
from .innovation_model import Joint
from .weak_readout import digest


def signals(x, m, masks, params, detail=False):
    preds = []
    local = []
    own = []
    history = []
    for mask in masks:
        o = m(x, mask.expand(len(x), -1, -1), loss=False, diagnose=True)
        preds.append(o["reconstruction"].flatten(-2))
        own.append(o["own"].flatten(-2))
        history.append(o["past"].flatten(-2))
        local.append(o["local"][:, :, -1, -1])
    y = torch.stack(preds, 1)
    r = x.mT[:, None] - y
    data = (
        r[..., -32:].flip(-1).cumsum(-1)[..., constants(x.device)[2]],
        context(x.mT, masks.repeat_interleave(16, -1)),
        r[..., -1].abs().mean(1),
        torch.stack(local, 1).mean(1),
    )
    local = score(data, params)[0]

    def keep(z):
        return torch.cat((z[:, :2], z[:, 5:6]), 1)

    # Ordering is official score, absolute residual, A2 interval diagnostic.
    full = dict(
        prediction=y, prior=torch.stack(history, 1), own=torch.stack(own, 1), residual=r
    )
    if not detail:
        full = {k: v[..., -1].mean(1) for k, v in full.items()}
    return dict(scores=keep(system(local)), channels=keep(local), **full)


@torch.no_grad()
def predict(x, checkpoint, calibration, device="cpu", cell=None, batch=16):
    if x.ndim != 3 or x.shape[1] != 192 or not np.isfinite(x).all():
        raise ValueError("Expected finite standardized [batch,192,channels]")
    torch.backends.cuda.matmul.allow_tf32 = False
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    m = Joint(ck["model_type"].split("_")[-1] if "model_type" in ck else cell)
    m.load_state_dict(ck["model"])
    m.to(device).eval()
    cal = torch.load(calibration, map_location=device, weights_only=False)
    assert cal["network"] == digest(Path(checkpoint))
    masks = evaluation_masks(x.shape[-1], device)
    rows = [
        signals(w, m, masks, cal["params"], True)
        for w in torch.as_tensor(x, dtype=torch.float32, device=device).split(batch)
    ]
    result = {k: torch.cat([v[k] for v in rows]).cpu().numpy() for k in rows[0]}
    result["mask"] = masks.cpu().numpy()
    result["threshold"] = cal["threshold"].reshape(-1, 6)[-1, [0, 1, 5]].cpu().numpy()
    result["exceed"] = result["scores"] > result["threshold"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "checkpoint", "calibration", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--cell", choices=list("ABCD"), help="required for synthetic weights only"
    )
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    np.savez_compressed(
        a.output,
        **predict(np.load(a.input), a.checkpoint, a.calibration, a.device, a.cell),
    )
