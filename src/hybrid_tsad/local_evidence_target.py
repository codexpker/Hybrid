"""Fit compact states only on training-role summaries; stream held-out endpoints."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .local_evidence import embedding
from .local_evidence_source import EDGE, OUT, load_head, network
from .native_v_conditioning import sha
from .timeradar_history_deviation_eval import load, position
from .timeradar_history_experiment import get_source
from .timeradar_history_paper import FROZEN, PAPER, SMD, read, scoring_input
from .timeradar_history_smd import array_hash
from .trajectory_experiment import ROLES, dump
from .unified_lag_features import target_windows
from .unified_lag_source import source_data


@torch.no_grad()
def source_reference(w, state):
    dest = w / OUT / f"replay_{state}.npz"
    head, cfg = load_head(w, state)
    net, parent = network(w, state)
    assert cfg["parent"] == parent
    groups = source_data(w)["fit"]
    with np.load(w / EDGE / "plans.npz") as p:
        plan = p["replay"] if state == "full" else p["replay"][:240]
        cal = p["source"][:2].reshape(-1, 3)
    keys = np.unique(np.vstack((plan.reshape(-1, 3), cal)), axis=0)
    summary = np.empty((len(keys), 8), np.float32)
    for group in (0, 1):
        ids = np.flatnonzero(keys[:, 0] == group)
        for batch in np.array_split(ids, max(1, int(np.ceil(len(ids) / 32)))):
            seq = []
            for key in keys[batch]:
                h, x, _ = get_source(groups, key, "cuda")
                seq.append(torch.cat((h, x), 1))
            summary[batch] = embedding(net, head, torch.cat(seq), cfg["floors"])[0].cpu().numpy()
    ix = position(keys, cal[None])[0]
    ref = summary[ix]
    np.savez_compressed(
        dest,
        keys=keys,
        h=summary,
        cal=ref,
        plan=position(keys, plan),
        head_sha=sha(w / OUT / f"{state}.pt"),
    )
    return len(keys)


def roles(w, d):
    x, origin, pub = scoring_input(w, d, "public")
    q, qo, query = scoring_input(w, d, "F")
    np.testing.assert_array_equal(q, x[qo - origin : qo - origin + len(q)])
    assert query[0] - 611 >= qo
    if d in ROLES:
        _, _, keys, p, _ = target_windows(w, d, "unified")
        assert tuple(pub) == tuple(p)
        ulo, uhi = ROLES[d]["U"]
        support = w / FROZEN / d / "F_support_full_normal_block"
        plan_file = w / EDGE / "plans.npz"
    else:
        spec = read(w / SMD / "contract.json")["entities"][d]
        ulo, uhi = spec["roles"]["U"]
        plan_file = w / SMD / "plans.npz"
        support = w / PAPER / d / "F_support_full_normal_block"
        assert array_hash(x[ulo - origin : uhi - origin]) == spec["U_numeric_sha256"]
    with np.load(plan_file) as p:
        u = p[d] + ulo + 99
    assert u.min() - 611 >= ulo and u.max() < uhi
    f = None
    if support.exists():
        receipt = read(support / "support.json")
        assert sha(support / "plan.npz") == receipt["plan_sha256"]
        with np.load(support / "plan.npz") as p:
            f = {k: p[k] + ulo for k in ("copy", "negative", "positive")}
            f["weights"] = p["weights"]
        for k in ("copy", "negative", "positive"):
            assert f[k].min() - 611 >= ulo and f[k].max() < uhi
    return x, origin, pub, query, u, f


class TargetState(torch.nn.Module):
    def __init__(self, head, cfg, reference, mode):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.zeros(8))
        self.log_gain = torch.nn.Parameter(torch.zeros(8))
        self.output = torch.nn.Linear(8, 1)
        self.output.load_state_dict(head.output.cpu().state_dict())
        self.output.requires_grad_(mode != "U")
        self.register_buffer("mu", reference.median(0).values)
        self.register_buffer("scale", reference.std(0, correction=0).clamp_min(0.01))
        self.register_buffer(
            "spread", torch.log1p(((reference - self.mu) / self.scale).abs()).median(0).values
        )
        self.register_buffer("cap", cfg["cap"].cpu())

    def factors(self):
        return 0.5 * self.shift.tanh(), 0.5 * self.log_gain.tanh()

    def forward(self, h):
        a, g = self.factors()
        adapted = self.mu + (h - self.mu - self.scale * a) * (-g).exp()
        return self.cap * self.output(adapted).squeeze(-1).tanh()

    def location(self, h):
        t = (h - self.mu) / self.scale
        a, g = self.factors()
        return F.smooth_l1_loss(t, a.expand_as(t)) + F.smooth_l1_loss(
            torch.log1p((t - a.detach()).abs()) - self.spread, g.expand_as(t)
        )


def adapt(head, cfg, state, mode, features, base, plans, replay, ri, ref, dest):
    head = head.cpu()
    model = TargetState(head, cfg, ref, mode)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.003, weight_decay=0
    )
    n = 2000 if mode == "U" else 240
    curve = []
    with torch.no_grad():
        teacher = head.delta(replay, model.cap)
    for i in range(n):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.003 * min(1, (i + 1) / (n // 10))
        u = features[plans["copy"][i]]
        r = replay[ri[i]]
        z0 = head.delta(u, model.cap).detach()
        loss = model.location(u) + model.location(r) + (model(r) - teacher[ri[i]]).square().mean()
        if mode != "U":
            loss = loss + (model(u) - z0).square().mean()
        if mode == "F":
            p = plans["positive"][i]
            q = plans["negative"][i]
            diff = base[p] + model(features[p]) - base[q] - model(features[q])
            loss = loss + (F.softplus(1 - diff) * plans["weights"]).sum() / plans["weights"].sum()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        opt.step()
        if i == 0 or (i + 1) % 100 == 0 or i + 1 == n:
            curve.append([i + 1, float(loss.detach())])
    torch.save(dict(model=model.state_dict(), mode=mode, parent=state, steps=n), dest)
    dump(
        dest.with_suffix(".json"),
        dict(
            steps=n,
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            sha256=sha(dest),
            curve=curve,
            shift=model.factors()[0].detach().tolist(),
            gain=model.factors()[1].detach().tolist(),
        ),
    )
    return model.cuda().eval()


def target(w, d, state):
    tick = time.monotonic()
    x, origin, pub, query, u, f = roles(w, d)
    head, cfg = load_head(w, state)
    net, parent = network(w, state)
    assert cfg["parent"] == parent
    path = w / OUT / "targets" / d / state
    path.mkdir(parents=True, exist_ok=True)
    if state == "initial" and not f:
        return
    qr = np.arange(*query)
    train = np.unique(
        np.concatenate(
            ([u.ravel()] if state == "full" else [])
            + ([f[k].ravel() for k in ("copy", "positive", "negative")] if f else [])
        )
    )
    if d in ROLES:
        ix, raw = load(w / EDGE, "unified" if state == "full" else "initial", d)
        vs = raw[:, 0].numpy()
    else:
        with np.load(w / OUT / "variance" / d / f"{state}.npz") as data:
            ix, vs = data["index"], data["V"]
            assert str(data["input_hash"]) == array_hash(x) and str(data["parent"]) == parent
    xv = torch.tensor(x, device="cuda")
    offset = torch.arange(-611, 1, device="cuda")

    @torch.no_grad()
    def batch(k):
        values = xv[torch.tensor(k - origin, device="cuda")[:, None] + offset]
        return embedding(net, head, values, cfg["floors"])

    ht = []
    for start in range(0, len(train), 32):
        ht.append(batch(train[start : start + 32])[0].cpu())
    ht = torch.cat(ht)
    b = torch.log1p(torch.from_numpy(vs[position(ix, train)]) / float(cfg["aV"])).float()
    with np.load(w / OUT / f"replay_{state}.npz") as p:
        assert str(p["head_sha"]) == sha(w / OUT / f"{state}.pt")
        replay, ri, ref = torch.from_numpy(p["h"]), p["plan"], torch.from_numpy(p["cal"])
    models = {}
    for mode in (("U",) if state == "full" else ()) + (
        ("F", "normal") if state == "full" and f else ("F",) if f else ()
    ):
        if mode == "U":
            plan = {"copy": position(train, u)}
        else:
            plan = {k: position(train, f[k]) for k in ("copy", "positive", "negative")}
            plan["weights"] = torch.tensor(f["weights"], dtype=torch.float32)
        models[mode] = adapt(
            head, cfg, state, mode, ht, b, plan, replay, ri, ref, path / (mode + ".pt")
        )
    head.cuda()
    keys = np.arange(*pub) if state == "full" else qr
    result = {}
    with torch.no_grad():
        for i in range(0, len(keys), 32):
            k = keys[i : i + 32]
            h, nocross = batch(k)
            v = torch.as_tensor(vs[position(ix, k)], device="cuda").to(h)
            base = torch.log1p(v / cfg["aV"])
            outputs = {
                "Z": base + head.delta(h, cfg["cap"]),
                "V": v,
                "no_cross": base + head.delta(nocross, cfg["cap"]),
            }
            outputs.update({m: base + n(h) for m, n in models.items()})
            for m, y in outputs.items():
                if state == "initial" and m != "F":
                    continue
                mask = (
                    np.ones(len(k), dtype=bool)
                    if m in ("Z", "V", "no_cross")
                    else (k >= query[0]) & (k < query[1])
                )
                if mask.any():
                    result.setdefault(m, []).append(y[mask].cpu().numpy())
    for m, vals in result.items():
        ids = keys if m in ("Z", "V", "no_cross") else qr
        values = np.concatenate(vals)
        assert len(ids) == len(values) and np.isfinite(values).all()
        np.savez_compressed(
            path / (m + ".npz"),
            index=ids,
            score=values,
            available=ids,
            current_start=ids - 99,
            history_start=ids - 611,
        )
    dump(
        path / "receipt.json",
        dict(
            task=d,
            state=state,
            parent=parent,
            head=sha(w / OUT / f"{state}.pt"),
            input_hash=array_hash(x),
            query=query,
            public=pub,
            train_points=len(train),
            u_plan=array_hash(u),
            support=bool(f),
            scores={m: sha(path / (m + ".npz")) for m in result},
            seconds=time.monotonic() - tick,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    w = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "reference":
        source_reference(w, sys.argv[3])
    else:
        target(w, sys.argv[2], sys.argv[3])
