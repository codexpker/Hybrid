"""Matched training. No target data, and no load of fitted P into T/TF."""

import sys
import time
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from ..conditional_local_events.train import (
    FOLDER as P,
    PARENT,
    CONFIG as BASE,
    signature,
    original,
    Source,
    Detector,
    source,
    digest,
    write,
    sample,
)
from .features import Response

ROOT = Path("results/conditional_response_1218_v1")
CONFIG = dict(
    **BASE,
    version=1,
    parent="8e8dd6a280117688086ad6225232f2fde4a130c0",
    P_sha="7c98db18f5d209779e4c179be7b3a762f8cb59c38b3f25a97eb58970de923a71",
    stream="049a65750019b79b0719184ab5bcf95af759e9bd7ef738b249aef5f4e5001565",
    own_signature="fa7bb550488c701e13f2616aec8e2a36dfce46fc372b952c0ffe65aa6e3cfab8",
)


def attach(m, mode):
    assert m.response is None
    m.response = Response(mode).to(m.proto.device)
    return m


def load(mode):
    folder = P if mode == "P" else ROOT / mode
    meta = json.loads((folder / "Z.json").read_text())
    assert digest(folder / "Z.pt") == meta["sha"] and meta["stream"] == CONFIG["stream"]
    m = Detector()
    if mode != "P":
        assert meta["mode"] == mode
        attach(m, mode)
    else:
        assert meta["sha"] == CONFIG["P_sha"]
    m.load_state_dict(
        torch.load(folder / "Z.pt", map_location="cpu", weights_only=True)["state"],
        strict=True,
    )
    return m.cuda().eval()


def initialize(groups, mode):
    anchor = original(groups, np.random.default_rng(0), 0).x[:1]
    own = PARENT / "own.pt"
    assert digest(own) == CONFIG["own_sha"]
    parent = torch.load(own, map_location="cpu", weights_only=True)
    torch.manual_seed(CONFIG["init_seed"])
    m = Detector().cuda()
    m.own.load_state_dict(parent["state"])
    m.context.encoder.load_state_dict(m.own.encoder.state_dict())
    assert signature(m.own, anchor) == parent["signature"] == CONFIG["own_signature"]
    initial = hashlib.sha256()
    for p in m.state_dict().values():
        initial.update(p.cpu().numpy().tobytes())
    return attach(m, mode), anchor, initial.hexdigest()


def train(mode):
    start = time.monotonic()
    dest = ROOT / mode
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "Z.pt"
    assert not path.exists()
    checks = json.loads((ROOT / "checks.json").read_text())
    groups = Source().groups["fit"]
    m, anchor, initial = initialize(groups, mode)
    assert initial == checks["initial"]
    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=CONFIG["wd"])
    rng = np.random.default_rng(CONFIG["training_stream"])
    sha = hashlib.sha256()
    losses = []
    for i in range(CONFIG["steps"]):
        batch = sample(groups, rng, i)
        for a in [batch.x, batch.local_label]:
            sha.update(a.cpu().numpy().tobytes())
        torch.cuda.manual_seed(CONFIG["init_seed"] * 10000 + i)
        opt.zero_grad(set_to_none=True)
        loss = source(m, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, CONFIG["clip"], error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if i < 3 or (i + 1) % 100 == 0:
            print(mode, i + 1, np.mean(losses[-100:]), time.monotonic() - start)
    sig = signature(m.own, anchor)
    assert sig == CONFIG["own_signature"] and sha.hexdigest() == CONFIG["stream"]
    weight = m.response.weight.detach()
    assert (weight[:, 76:].norm() > 0).item() == (mode == "TF")
    meta = dict(
        mode=mode,
        config=CONFIG,
        initial=initial,
        signature=sig,
        stream=sha.hexdigest(),
        parameters=sum(p.numel() for p in m.parameters()),
        trainable=sum(p.numel() for p in params),
        time_norm=float(weight[:, :76].norm()),
        band_norm=float(weight[:, 76:].norm()),
    )
    torch.save(dict(state=m.state_dict(), **meta), path)
    write(
        dest / "Z.json",
        dict(
            **meta,
            sha=digest(path),
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("sealed", mode, digest(path))


if __name__ == "__main__":
    torch.set_num_threads(1)
    train(sys.argv[1])
