"""Pre-register and verify the streams before any optimizer step."""

import hashlib
import json
import sys
import time
from pathlib import Path
import pandas as pd
import torch
from torch.nn.functional import softplus
from ..conditional_response import train as parent
from ..conditional_local.loss import source_from_output, source
from ..conditional_local_events.checks import verify
from ..lag_masked.data import Source, digest, write
from .sampling import CONFIG, batches

ROOT = Path("results/tf_balance_1218_v1")
PLAN = ROOT / "plan.json"


def code():
    here = Path(__file__).parent
    return {
        p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in [
            here / "sampling.py",
            here / "train.py",
            here.parent / "conditional_local/loss.py",
        ]
    }


def load(arm):
    assert digest(parent.ROOT / "TF/Z.pt") == CONFIG["sha"]
    if arm in ("P", "TF"):
        return parent.load(arm)
    assert arm in ("R", "B", "C")
    path = ROOT / arm / "Z.pt"
    assert digest(path) == json.loads(path.with_suffix(".json").read_text())["sha"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["arm"] == arm and ck["config"] == CONFIG
    m = parent.attach(parent.Detector(), "TF")
    m.load_state_dict(ck["state"], strict=True)
    return m.cuda().eval()


def gpu(b):
    for k in ("x", "observed", "local_label", "normal_reference"):
        setattr(b, k, getattr(b, k).cuda())
    return b


def permit(m):
    m.eval().requires_grad_(False)
    m.compare.train().requires_grad_(True)
    m.response.weight.requires_grad_(True)
    allowed = {n: p for n, p in m.named_parameters() if p.requires_grad}
    assert set(allowed) == {"response.weight"} | {
        f"compare.{i}.{k}" for i in [0, 2, 4] for k in ["weight", "bias"]
    }
    return allowed


def checksum(ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def probe(m, b, allowed):
    m.eval()
    o = m(b.x, b.observed)
    stats = dict(
        frozen=checksum(t for n, t in m.state_dict().items() if n not in allowed),
        condition=checksum(t for row in o["rows"] for t in row[1:]),
        score=checksum([o["system"], o["local"]]),
    )
    m.compare.train()
    return stats


def pair(s, order):
    q = s[order[:4]]
    return softplus(q[:2, None] - q[None, 2:]).mean()


def objective(m, b, order, weight):
    o = m(b.x, b.observed)
    base = source_from_output(m, b, o)
    extra = pair(o["system"], order) if order is not None else base.new_zeros(())
    return base + weight * extra, base, extra


def preflight(groups, start):
    assert not PLAN.exists()
    audit = {}
    for i, _, b, order, seed in batches(groups, audit):
        pass
    b = gpu(b)
    m = load("TF")
    checks = verify(m)
    params = permit(m)
    s = torch.arange(8.0, device="cuda", requires_grad=True)
    pair(s, order).backward()
    assert s.grad[order].sign().tolist() == [1, 1, -1, -1, 0, 0, 0, 0]
    initial = probe(m, b, params)
    with torch.no_grad():
        x = b.x.clone()
        v = b.observed.clone()
        v[:, 2, 100:] = False
        a = m.eval()(x, v)
        x[:, 2, 100:] = 100
        z = m(x, v)
        assert torch.equal(a["local"], z["local"])
        assert all(not t.requires_grad for row in z["rows"] for t in row[1:])
    m.compare.train()
    grads = []
    for w in [None, 0.0, 0.5]:
        m.zero_grad(set_to_none=True)
        torch.cuda.manual_seed(seed)
        loss = source(m, b) if w is None else objective(m, b, order, w)[0]
        loss.backward()
        assert all(p.grad is None for n, p in m.named_parameters() if n not in params)
        grads.append(checksum([loss] + [p.grad for p in params.values()]))
    assert grads[0] == grads[1] != grads[2]
    assert probe(m, b, params) == initial
    write(
        PLAN,
        dict(
            config=CONFIG,
            code=code(),
            audit=audit,
            checks=checks,
            initial=initial,
            grads=grads,
            allowed=list(params),
            trainable=sum(t.numel() for t in params.values()),
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print(initial, audit["hashes"], audit["counts"])


def train(arm, groups, start):
    assert arm in ("R", "B", "C")
    dest = ROOT / arm
    dest.mkdir(exist_ok=True)
    assert not (dest / "Z.pt").exists()
    plan = json.loads(PLAN.read_text())
    assert plan["config"] == CONFIG and plan["code"] == code()
    m = load("TF")
    params = permit(m)
    audit = {}
    # The last balanced FIT batch is the common evaluation-mode anchor.
    for _, _, anchor, _, _ in batches(groups, audit):
        pass
    assert audit == plan["audit"]
    anchor = gpu(anchor)
    before = probe(m, anchor, params)
    assert before == plan["initial"]
    opt = torch.optim.AdamW(params.values(), lr=CONFIG["lr"], weight_decay=CONFIG["wd"])
    trace = []
    actual = {}
    for i, old, new, order, seed in batches(groups, actual):
        b = gpu(old if arm == "R" else new)
        torch.cuda.manual_seed(seed)
        opt.zero_grad(set_to_none=True)
        loss, base, extra = objective(
            m,
            b,
            order if arm != "R" else None,
            CONFIG["coefficient"] if arm == "C" else 0.0,
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            params.values(), CONFIG["clip"], error_if_nonfinite=True
        )
        opt.step()
        trace.append(
            dict(
                step=i + 1,
                base=base.item(),
                pair=extra.item(),
                total=loss.item(),
                norm=norm.item(),
            )
        )
        if not i or (i + 1) % 100 == 0:
            print(arm, trace[-1], time.monotonic() - start)
    assert actual == audit
    after = probe(m, anchor, params)
    assert after["score"] != before["score"]
    assert all(after[k] == before[k] for k in ["frozen", "condition"])
    pd.DataFrame(trace).to_csv(dest / "trace.csv", index=False)
    meta = dict(
        arm=arm,
        config=CONFIG,
        plan=digest(PLAN),
        stream=audit["hashes"]["R" if arm == "R" else "BC"],
        before=before,
        after=after,
        trace=digest(dest / "trace.csv"),
    )
    path = dest / "Z.pt"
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
    print("sealed", arm, digest(path))


if __name__ == "__main__":
    torch.set_num_threads(1)
    start = time.monotonic()
    groups = Source().groups["fit"]
    if sys.argv[1] == "check":
        preflight(groups, start)
    else:
        train(sys.argv[1], groups, start)
