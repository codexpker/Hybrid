"""Independent inference. No project data folders needed. Windows are standardized upstream."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .fusion_features import reliability
from .fusion_score import calibrated
from .guided_model import Guided
from .guided_score import extract, score
from .model import MaskedDetector
from .weak_readout import digest


def network(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "read.guide" in state["model"]:
        m = Guided(state["model_type"].split("_")[-1])
    else:
        assert state["model_type"] == "range_restored"
        m = MaskedDetector("full", restore_range=True)
    m.load_state_dict(state["model"])
    return m.eval().to(device)


@torch.no_grad()
def predict(x, c, relation, params, ref, tag="B1", device="cpu", bs=32):
    assert x.ndim == 3 and x.shape[1] == 192 and np.isfinite(x).all()
    torch.backends.cuda.matmul.allow_tf32 = False
    net = network(c, device)
    if tag == "OLS":
        branch = "regression"
    else:
        branch = network(relation, device)
        assert branch.model_type == "guided_" + ("B1time" if tag == "Time" else tag)
    p = torch.load(params, map_location=device, weights_only=False)
    if "network" in p:
        assert p["network"] == ("regression" if tag == "OLS" else digest(relation))
    values = []
    for start in range(0, len(x), bs):
        w = torch.as_tensor(x[start : start + bs], dtype=torch.float32, device=device)
        data = extract(w, branch)[0]
        values.append(
            torch.stack(
                [
                    net.score(w),
                    reliability(data[1]),
                    data[-1].mean(1),
                    score(data, p["params"])[0][:, -1].max(-1).values,
                ],
                1,
            )
        )
    cv, r, v, a2 = torch.cat(values).cpu().numpy().T
    s, cut, g = calibrated(
        ref, dict(C=cv, R=r, **{tag: v, tag + "_a2": a2}), (tag,), False
    )
    return dict(
        **s,
        reliability=r,
        gate=g[tag],
        names=np.array(list(s)),
        thresholds=np.array(list(cut.values())),
        exceed=np.column_stack([s[k] > cut[k] for k in s]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("windows", "c", "relation", "params", "ref", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--tag", choices=("B1", "OLS", "Time", "B2"), default="B1")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    np.savez_compressed(
        args.out,
        **predict(
            np.load(args.windows),
            args.c,
            args.relation,
            args.params,
            dict(np.load(args.ref)),
            args.tag,
            args.device,
        ),
    )
