"""Native inference for preprocessed (batch, channels, 192) FP32 windows."""

import argparse
import numpy as np
import torch
from .train import load


@torch.inference_mode()
def predict(net, x, observed=None):
    assert x.ndim == 3 and x.shape[-1] == 192 and x.dtype == torch.float32
    return net(x, x.isfinite() if observed is None else observed)["system"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["H", "F", "TF", "F-ref"])
    parser.add_argument("windows")
    parser.add_argument("output")
    args = parser.parse_args()
    net = load(args.mode)
    x = np.load(args.windows, allow_pickle=False)
    y = [predict(net, b.cuda()).cpu() for b in torch.from_numpy(x).split(8)]
    with open(args.output, "xb") as f:
        np.save(f, torch.cat(y).numpy())
