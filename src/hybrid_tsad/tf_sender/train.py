"""Frozen TF + exactly one sender matrix. No target access or dropout."""

import sys
import time
import json
import hashlib
from pathlib import Path
import pandas as pd
import torch
from ..tf_balance import train as base
from ..conditional_local.loss import source_from_output
from ..conditional_local.own import SCALES, normalize
from ..lag_masked.data import digest, write, Source
from .checks import check
from .outgoing import Outgoing

ROOT = Path("results/tf_sender_1218_v1")
CONFIG = dict(
    version=1,
    parent="09df78d3c0131ed245b006bc3c6cd7fe950a49f4",
    tf=base.CONFIG["sha"],
    plan="02f5f4ae90c760ac2deeb698a0dc71ba3b208ba2402c73ea40640daa826eb276",
    stream="17f780f08de54b03bb616482ef2b62a5e19e02091076830376053999ff353dc9",
    seed=2025,
    batch=8,
    steps=1200,
    lr=0.0001,
    wd=0.0001,
    clip=1.0,
    gate=dict(
        both_positive=True,
        mean=0.005,
        smd=15,
        skab=17,
        without37_positive=True,
        max_loss=0.005,
        max_rank_loss=0.02,
        info_mean_positive=True,
        info_joint_domains=1,
        timing=0.93,
        h=0.88,
    ),
)
PLAN = ROOT / "plan.json"


def read(p):
    return json.loads(p.read_text())


def code():
    here = Path(__file__).parent
    return {
        p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in [
            here / "outgoing.py",
            here / "checks.py",
            here / "train.py",
            here.parent / "conditional_local_events/detector.py",
        ]
    }


def new(mode):
    assert mode in ("H", "F")
    m = base.load("TF").requires_grad_(False)
    m.outgoing = Outgoing(mode).cuda()
    m.eval()
    assert not any(t.training for t in m.modules())
    assert [n for n, p in m.named_parameters() if p.requires_grad] == [
        "outgoing.weight"
    ]
    assert m.outgoing.weight.numel() == 5888
    return m


def load(mode):
    if mode in ("P", "TF"):
        return base.load(mode)
    key = "F" if mode == "F-ref" else mode
    p = ROOT / key / "Z.pt"
    assert read(p.with_suffix(".json"))["sha"] == digest(p)
    ck = torch.load(p, map_location="cpu", weights_only=True)
    assert ck["mode"] == key and ck["config"] == CONFIG
    m = new(key)
    m.load_state_dict(ck["state"], strict=True)
    if mode == "F-ref":
        m.outgoing.mode = "H"
    return m.eval()


def optimizer(m):
    opt = torch.optim.AdamW(
        [m.outgoing.weight], lr=CONFIG["lr"], weight_decay=CONFIG["wd"]
    )
    assert len(opt.param_groups) == 1 and opt.param_groups[0]["params"] == [
        m.outgoing.weight
    ]
    return opt


@torch.no_grad()
def probe(m, b):
    assert not any(t.training for t in m.modules())
    o = m(b.x, b.observed)
    x, v, _ = normalize(b.x, b.observed)
    return dict(
        frozen=base.checksum(
            t for n, t in m.state_dict().items() if n != "outgoing.weight"
        ),
        own=base.checksum(m.own(x, v, n)[0] for n in SCALES),
        predictions=base.checksum(t for row in o["rows"] for t in row[1:]),
        score=base.checksum([o["local"], o["system"]]),
    )


def step(m, opt, b):
    opt.zero_grad(set_to_none=True)
    o = m(b.x, b.observed)
    assert all(not t.requires_grad for row in o["rows"] for t in row[1:])
    loss = source_from_output(m, b, o)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        [m.outgoing.weight], CONFIG["clip"], error_if_nonfinite=True
    )
    g = o["outgoing"]
    z = torch.stack(o["delta"], 2).detach()
    return g, dict(
        loss=loss.item(),
        norm=norm.item(),
        nonzero=(g != 0).float().mean().item(),
        input_rms=g.square().mean().sqrt().item(),
        delta_rms=z.square().mean().sqrt().item(),
    )


def prepare(groups, start):
    assert not PLAN.exists()
    parent = base.load("TF")
    tests = check(parent)
    audit = {}
    for _, _, anchor, _, _ in base.batches(groups, audit):
        pass
    assert (
        digest(base.PLAN) == CONFIG["plan"]
        and audit == read(base.PLAN)["audit"]
        and audit["hashes"]["BC"] == CONFIG["stream"]
    )
    b = base.gpu(anchor)
    reference = probe(parent, b)
    initial = {}
    for mode in ["H", "F"]:
        m = new(mode)
        assert probe(m, b) == reference
        opt = optimizer(m)
        _, stats = step(m, opt, b)
        assert stats["norm"] > 0 and stats["delta_rms"] == 0
        assert all(
            p.grad is None for n, p in m.named_parameters() if n != "outgoing.weight"
        )
        initial[mode] = stats
    write(
        PLAN,
        dict(
            config=CONFIG,
            code=code(),
            tests=tests,
            reference=reference,
            initial=initial,
            counts=audit["counts"],
            hashes=audit["hashes"],
            seconds=time.monotonic() - start,
        ),
    )
    print(read(PLAN)["initial"])


def train(mode, groups, start):
    plan = read(PLAN)
    assert (
        plan["config"] == CONFIG
        and code() == plan["code"]
        and digest(base.PLAN) == CONFIG["plan"]
    )
    dest = ROOT / mode
    dest.mkdir()
    m = new(mode)
    opt = optimizer(m)
    audit = {}
    for _, _, anchor, _, _ in base.batches(groups, audit):
        pass
    assert audit == read(base.PLAN)["audit"]
    anchor = base.gpu(anchor)
    assert probe(m, anchor) == plan["reference"]
    trace = []
    probes = {}
    stream = {}
    lo = torch.full((92,), torch.inf, device="cuda")
    hi = -lo
    counts = [0, 0, 0, 0]
    for i, _, b, _, _ in base.batches(groups, stream):
        counts[{0: 0, 1: 1, 2: 2, 3: 0, 4: 1, 5: 3}[i % 6]] += len(b.x)
        g, stats = step(m, opt, base.gpu(b))
        lo = torch.minimum(lo, g.amin((0, 1, 2)))
        hi = torch.maximum(hi, g.amax((0, 1, 2)))
        opt.step()
        trace.append(dict(step=i + 1, **stats))
        if i + 1 in (1, 600, 1200):
            p = probe(m, anchor)
            assert all(
                p[k] == plan["reference"][k] for k in ["frozen", "own", "predictions"]
            )
            probes[str(i + 1)] = p
        if not i or (i + 1) % 100 == 0:
            print(mode, trace[-1], time.monotonic() - start)
    assert counts == [3200, 3200, 1600, 1600] and stream == audit
    pr = m.outgoing
    m.outgoing = None
    assert probe(m, anchor) == plan["reference"]
    m.outgoing = pr
    pd.DataFrame(trace).to_csv(dest / "trace.csv", index=False)
    path = dest / "Z.pt"
    torch.save(dict(config=CONFIG, mode=mode, state=m.state_dict()), path)
    write(
        dest / "Z.json",
        dict(
            mode=mode,
            sha=digest(path),
            plan=digest(PLAN),
            probes=probes,
            disabled_exact=True,
            counts=counts,
            stream=stream["hashes"]["BC"],
            events=stream["counts"],
            trace=digest(dest / "trace.csv"),
            effective=(hi - lo > 1e-7).sum().item(),
            inactive=torch.where(hi - lo <= 1e-7)[0].tolist(),
            weight_norm=m.outgoing.weight.detach().norm().item(),
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("sealed", mode, digest(path))


if __name__ == "__main__":
    torch.set_num_threads(1)
    start = time.monotonic()
    groups = Source().groups["fit"]
    if sys.argv[1] == "check":
        prepare(groups, start)
    else:
        train(sys.argv[1], groups, start)
