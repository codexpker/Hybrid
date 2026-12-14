"""Label-free inference for the predeclared eight-channel synthetic experiments."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from .model import MaskedDetector, evaluation_masks
from .weak_readout import SHA, digest
from .interval_relation_bank import intervention, pack
from .interval_relation_readout import channels


@torch.inference_mode()
def predict(windows, checkpoint, calibration, device):
    """Input is already in generator units. Do not normalize using test records."""
    if (
        windows.ndim != 3
        or tuple(windows.shape[1:]) != (192, 8)
        or not len(windows)
        or not np.isfinite(windows).all()
    ):
        raise ValueError("Expected finite [N,192,8] generator-scale windows")
    cal = json.loads(calibration.read_text())
    if digest(checkpoint) != cal["checkpoint"]:
        raise ValueError("Calibration / checkpoint mismatch")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert SHA[state["seed"]] == state["parent"]
    model = MaskedDetector("full", restore_range=True).eval()
    model.load_state_dict(state["model"], strict=True)
    model.to(device)
    masks = evaluation_masks(8, device)
    values = []
    for j in range(0, len(windows), 128):
        x = torch.as_tensor(windows[j : j + 128], dtype=torch.float32, device=device)
        hat, *extra = intervention(model, x, masks)
        values.append(pack(x.mT, hat, extra).cpu().numpy())
    data = np.concatenate(values)
    out = {}
    for name, cut in cal["thresholds"].items():
        ch = channels(data, cal, name)
        score = (
            ch.max(-1)
            if name == "interval"
            else (data[:, 64] if name == "official" else ch.mean(-1))
        )
        out[name] = score
        out[name + "_channels"] = ch
        out[name + "_alarm"] = score > cut[1]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("windows", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    results = predict(
        np.load(args.windows, allow_pickle=False),
        args.checkpoint,
        args.calibration,
        args.device,
    )
    np.savez(args.output, **results)
