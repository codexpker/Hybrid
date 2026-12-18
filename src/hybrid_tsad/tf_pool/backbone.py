"""Matched training. No target data, and no load of fitted P into T/TF."""

import sys
import time
import hashlib

import numpy as np
import torch
from ..conditional_response.train import (
    PARENT,
    CONFIG as OLD,
    attach,
    original,
    Detector,
    signature,
    Source,
    digest,
    write,
    sample,
    source,
)
from .common import register, check, folder, CFG, read


def config(seed):
    identity = CFG["own"][str(seed)]
    return dict(
        seed=seed,
        init_seed=20000 + seed,
        own_sha=identity["sha"],
        own_signature=identity["signature"],
        training_stream=CFG["tf_stream"],
        steps=CFG["steps"],
        stream=CFG["tf_hash"],
        lr=CFG["lr"][0],
        wd=CFG["wd"],
        clip=CFG["clip"],
    )


def initialize(groups, mode, seed):
    CONFIG = config(seed)
    anchor = original(groups, np.random.default_rng(0), 0).x[:1]
    own = PARENT.parent / str(seed) / "own.pt"
    info = read(own.with_suffix(".json"))
    assert (
        info["steps"] == 500
        and info["seed"] == seed
        and info["stream"] == CFG["own"][str(seed)]["stream"]
    )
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


def train(seed):
    assert seed in (2026, 2027)
    register(seed)
    mode = "TF"
    CONFIG = config(seed)
    start = time.monotonic()
    dest = folder(seed) / mode
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "Z.pt"
    assert not path.exists()

    groups = Source().groups["fit"]
    m, anchor, initial = initialize(groups, mode, seed)
    assert (
        CONFIG["stream"] == OLD["stream"]
        and CONFIG["training_stream"] == OLD["training_stream"]
    )
    audit = []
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
        norm = torch.nn.utils.clip_grad_norm_(
            params, CONFIG["clip"], error_if_nonfinite=True
        )
        opt.step()
        if i + 1 in (1, 1000, 2000):
            assert signature(m.own, anchor) == CONFIG["own_signature"]
            audit.append(
                dict(
                    step=i + 1,
                    gradient=float(norm),
                    loss=float(loss.detach()),
                    dropout=CONFIG["init_seed"] * 10000 + i,
                )
            )
        losses.append(float(loss.detach()))
        if i < 3 or (i + 1) % 100 == 0:
            print(mode, i + 1, np.mean(losses[-100:]), time.monotonic() - start)
    sig = signature(m.own, anchor)
    assert sig == CONFIG["own_signature"] and sha.hexdigest() == CONFIG["stream"]
    weight = m.response.weight.detach()
    assert (weight[:, 76:].norm() > 0).item() == (mode == "TF")
    meta = dict(
        audit=audit,
        registration=check(seed),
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
    train(int(sys.argv[1]))
