"""Independent CLI. Input already standardized windows [batch,192,channels]."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .guided_model import Guided
from .guided_score import READS, channel_score
from .model import MaskedDetector
from .weak_readout import digest


@torch.no_grad()
def predict(windows, checkpoint, calibration, device):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = ck["model"]
    if "read.guide" in weights:
        arm = ck.get(
            "model_type", "guided_B2" if "read.mix" in weights else "guided_B1"
        ).split("_")[-1]
        net = Guided(arm)
    else:
        net = MaskedDetector("full", restore_range=True)
    net.load_state_dict(weights)
    net.to(device).eval()
    cal = torch.load(calibration, map_location=device, weights_only=False)
    if "network" in cal and cal["network"] != digest(Path(checkpoint)):
        raise ValueError("Mismatched calibration")
    threshold = cal["threshold"]
    if threshold.ndim == 2:
        threshold = threshold[1]
    x = torch.as_tensor(windows, dtype=torch.float32, device=device)
    if x.ndim != 3 or x.shape[1] != 192 or not torch.isfinite(x).all():
        raise ValueError("Expected complete W192 windows")
    parts = [channel_score(v, net, cal["params"]) for v in x.split(32)]
    local, system = map(torch.cat, zip(*parts))
    return dict(
        names=np.asarray(READS),
        channels=local.cpu().numpy(),
        system=system.cpu().numpy(),
        exceed=(system > threshold).cpu().numpy(),
        threshold=threshold.cpu().numpy(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["input", "checkpoint", "calibration", "output"]:
        p.add_argument(field, type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    np.savez_compressed(
        args.output,
        **predict(np.load(args.input), args.checkpoint, args.calibration, args.device),
    )
