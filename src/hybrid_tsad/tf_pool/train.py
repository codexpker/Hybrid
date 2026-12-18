"""Same V3 microbatch gradient and loss, with seed-indexed plans."""

import sys
import time
import hashlib
from pathlib import Path
import torch
import pandas as pd
from ..conditional_response.campaign import wait
from ..tf_multiscale.train import (
    draw,
    diagnostics,
    Micro,
    vector,
    scales,
    Source,
    previous,
)
from ..tf_multiscale.checks import original, isolation
from ..lag_masked.preserved_own_read.run import network
from .common import CFG, folder, write, digest, check
from .model import Model


def schedule(seed, key):
    source = Source()
    if key == "A-MS":
        plan, h = source.schedule(seed, "warm", 2000, 8)
        assert h == CFG["warm"][str(seed)]
        return source, plan
    assert source.schedule(seed, "adapt", 2000, 8)[1] == CFG["dn"][str(seed)]["plan"]
    return previous.source(seed)


def prepare(seed):
    root = folder(seed)
    check(seed)
    start = time.monotonic()
    spec = CFG["dn"][str(seed)]
    old = network(Path(spec["path"]), spec["checkpoint"], "DN-Read", "cuda")
    state = {
        k: v
        for k, v in old.state_dict().items()
        if k.startswith(("encoder.", "head.", "read.ar.")) or k == "read.offset"
    }
    p = root / "own16.pt"
    assert not p.exists()
    torch.save(state, p)
    write(
        root / "checks.json",
        dict(extracted=digest(p), seed=seed, dn=spec["checkpoint"]),
    )
    src, plan = schedule(seed, "A-MS")
    schedule(seed, "AR16")
    model = Model(seed, ["A-MS"], training="A-MS")
    tests = {}
    for j in range(2):
        b = draw(src, plan, 0, j)[:2]
        tests[str(j)] = original(model, old, b)
        isolation(model, b)
    write(
        root / "ready.json",
        dict(
            tests=tests,
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


def train(seed, key):
    ROOT = folder(seed)
    start = time.monotonic()
    stamp = check(seed)
    d = ROOT / key
    d.mkdir(exist_ok=True)
    assert not (d / "final.pt").exists()
    src, plan = schedule(seed, key)
    m = Model(seed, [key], training=key)
    anchor = draw(src, plan, 0, 0)
    if key == "AR16":
        with torch.no_grad():
            assert torch.equal(m(anchor), Model(seed, ["A16"])(anchor))
    if key == "AR-MS":
        from ..tf_multiscale.checks import isolation

        with torch.no_grad():
            parent = Model(seed, ["A-MS"])
            assert torch.equal(m(anchor), parent(anchor))
            isolation(m, anchor)
    params = list(m.target(key).parameters())
    opt = torch.optim.AdamW(
        params, lr=CFG["lr"][CFG["neural"].index(key)], weight_decay=CFG["wd"]
    )
    assert set(opt.param_groups[0]["params"]) == set(params)
    init = vector(params)
    audit = {"0": dict(**diagnostics(m, key, anchor), update=0.0)}
    workers = [Micro(m, key, draw(src, plan, 0, j)) for j in range(2)]
    trace = []
    complete = 0
    for i in range(2000):
        opt.zero_grad(set_to_none=False)
        batches = [draw(src, plan, i, j) for j in range(2)]
        vals = torch.stack([w(b) for w, b in zip(workers, batches)])
        complete += int(sum(b.isfinite().all((1, 2)).sum() for b in batches))
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        trace.append([i + 1, norm.item(), *vals.flatten().tolist()])
        if i + 1 in (1, 1000, 2000):
            probe = diagnostics(m, key, anchor)
            assert probe["frozen"] == audit["0"]["frozen"]
            audit[str(i + 1)] = dict(
                **probe, update=(vector(params) - init).norm().item()
            )
        if not i or (i + 1) % 100 == 0:
            print(key, i + 1, vals.mean().item(), norm.item(), time.monotonic() - start)
    pd.DataFrame(
        trace,
        columns=["step", "norm"]
        + [f"{name}_{n}" for name in ["TEP", "HAI"] for n in scales(key)],
    ).to_csv(d / "trace.csv", index=False)
    path = d / "final.pt"
    torch.save(m.target(key).state_dict(), path)
    seconds = time.monotonic() - start
    write(
        d / "final.json",
        dict(
            key=key,
            config=stamp,
            sha=digest(path),
            audit=audit,
            init=hashlib.sha256(init.cpu().numpy().tobytes()).hexdigest(),
            complete=complete,
            windows=32000,
            scales=scales(key),
            seconds=seconds,
            windows_per_sec=32000 / seconds,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("sealed", key, digest(path))


if __name__ == "__main__":
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    assert seed in (2026, 2027)
    root = folder(seed)
    wait(root / "TF/Z.json")
    if sys.argv[2] == "A-MS":
        prepare(seed)
        train(seed, "A-MS")
        train(seed, "AR-MS")
    else:
        assert sys.argv[2] == "AR16"
        wait(root / "ready.json")
        train(seed, "AR16")
