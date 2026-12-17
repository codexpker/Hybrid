"""Fixed 2025 Z schedule. No target inputs."""

import json
import time
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from ..conditional_local.train import ROOT as OLD, signature
from ..conditional_local.semantic_data import sample as original
from ..conditional_local.loss import source
from ..lag_masked.data import Source, digest, write
from .detector import Detector
from .events import sample
from .checks import verify

ROOT = Path("results/conditional_local_events_v1")
FOLDER = ROOT / "2025"
PARENT = OLD / "full/2025"
CONFIG = dict(
    seed=2025,
    steps=2000,
    lr=0.0003,
    wd=0.0001,
    clip=1.0,
    batch=8,
    init_seed=22025,
    training_stream=718251301,
    holdout_stream=718251302,
    own_sha="3674a123937973141e6c61c6dfd881a1decd7f64870206fae9c56a1711e5e25e",
)


def load(old=False):
    path = (PARENT if old else FOLDER) / "Z.pt"
    assert digest(path) == json.loads(path.with_suffix(".json").read_text())["sha"]
    from ..conditional_local.detector import Detector as Legacy

    m = Legacy() if old else Detector()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return m.cuda().eval()


def train():
    start = time.monotonic()
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / "Z.pt"
    assert not path.exists()
    groups = Source().groups["fit"]
    anchor = original(groups, np.random.default_rng(0), 0).x[:1]
    own = PARENT / "own.pt"
    assert digest(own) == CONFIG["own_sha"]
    parent = torch.load(own, map_location="cpu", weights_only=True)
    torch.manual_seed(CONFIG["init_seed"])
    m = Detector().cuda()
    m.own.load_state_dict(parent["state"])
    m.context.encoder.load_state_dict(m.own.encoder.state_dict())
    sig = signature(m.own, anchor)
    assert sig == parent["signature"]
    print("own", sig, verify(m))
    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=CONFIG["wd"])
    rng = np.random.default_rng(CONFIG["training_stream"])
    sha = hashlib.sha256()
    counts = Counter()
    losses = []
    for i in range(CONFIG["steps"]):
        batch = sample(groups, rng, i)
        for a in [batch.x, batch.local_label]:
            sha.update(a.cpu().numpy().tobytes())
        counts.update(f"{r['domain']}_{r['kind']}" for r in batch.edit_metadata)
        torch.cuda.manual_seed(CONFIG["init_seed"] * 10000 + i)
        opt.zero_grad(set_to_none=True)
        loss = source(m, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, CONFIG["clip"], error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if i < 3 or (i + 1) % 100 == 0:
            print(i + 1, np.mean(losses[-100:]), time.monotonic() - start)
    assert sig == signature(m.own, anchor)
    meta = dict(
        config=CONFIG,
        signature=sig,
        stream=sha.hexdigest(),
        counts=dict(counts),
        check=verify(m),
        parameters=sum(p.numel() for p in m.parameters()),
        trainable=sum(p.numel() for p in params),
    )
    torch.save(dict(state=m.state_dict(), **meta), path)
    write(
        path.with_suffix(".json"),
        dict(
            **meta,
            sha=digest(path),
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print(path, meta)


if __name__ == "__main__":
    torch.set_num_threads(1)
    train()
