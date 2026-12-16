"""Source-only, fixed budget, full-network continuation from authenticated Time-Base."""

import sys
import json
from hashlib import sha256
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from .. import engine as E, correspondence_predict as fast, correspondence_train as tr
from ..data import Source, write
from ..innovation_model import Joint
from ..model import evaluation_masks
from ..time_generic_attribution.design import digest, info
from .design import ARMS, CFG, PLAN, Cell, NAMES
from .objective import delta, loss, additive_check
from .quartets import bank, folder


def initial(c):
    E.configure(44000 + c.seed)
    p = c.parent
    assert digest(p["path"]) == p["sha256"]
    ck = torch.load(p["path"], map_location="cpu", weights_only=True)
    assert (
        ck["model_type"] == "innovation_C"
        and ck["step"] == 2000
        and ck["seed"] == c.seed
    )
    assert ck["weight"] == 0 and ck["plan"] == p["plan"]
    m = Joint("C")
    m.load_state_dict(ck["model"])
    assert all(p.requires_grad for p in m.parameters())
    return m.cuda().eval()


def source(c):
    if c.kind == "syn":
        assert c.parent["plan"] == CFG["synthetic_normal"]
        return None
    src = Source()
    plan, h = src.schedule(c.seed, "adapt", 2000, 8)
    assert h == c.parent["plan"]
    return src, plan


def batches(c):
    return [bank(d, "fit", True) for d in c.sources]


def tensor(a):
    return torch.as_tensor(np.array(a, copy=True), device="cuda")


def view(m, x, group, fn=fast.forward):
    z = x.flatten(0, 1)
    mask = evaluation_masks(z.size(-1), z.device)[group].expand(len(z), -1, -1)
    return fn(m, z, mask)[0].reshape(-1, 4)


def aux(net, arm, banks, step, scales, coef):
    assert not net.training and torch.is_grad_enabled()
    out = []
    for a, scale in zip(banks, scales, strict=True):
        s = view(net, tensor(a[step * 2 : step * 2 + 2]), step % 5)
        u = loss(s, scale, arm).mean()
        (u * (coef / len(scales))).backward()
        out.append(torch.stack([u.detach(), delta(s.detach()).mean()]))
    return torch.stack(out).mean(0)


def group_grads(net):
    def norm(sub):
        return (
            torch.cat(
                [
                    t.grad.flatten()
                    for name, t in net.named_parameters()
                    if t.grad is not None
                    and (
                        name.startswith(sub + ".")
                        and not (sub == "read" and name.startswith("read.ar."))
                    )
                ]
            )
            .norm()
            .item()
        )

    return {
        k: norm(v)
        for k, v in zip(
            ("encoder", "read", "history", "head"),
            ("encoder", "read", "read.ar", "head"),
        )
    }


def bypass(m, z, mask):
    pred = m(z, mask, loss=False, diagnose=True)["own"][:, :, -1, :]
    obs = z.mT[..., -16:]
    emb = m.encoder.patch_embedding
    score = (obs[..., -1] - pred[..., -1]).abs() + (
        1 - F.cosine_similarity(emb(obs), emb(pred), dim=-1, eps=1e-8)
    )
    return (score.mean(1),)


def check(m, x, a):
    m.zero_grad(set_to_none=True)
    own = torch.stack([view(m, x, g, bypass) for g in range(5)])
    d = delta(own.mean(0))
    d.sum().backward()
    v = tr.vectors(m, True)
    result = dict(
        own_max_view_D=delta(own.detach()).abs().max().item(),
        own_max_D=d.detach().abs().max().item(),
        own_grad_norm=v.norm().item(),
        own_grad_max=v.abs().max().item(),
    )
    assert result["own_max_view_D"] < 1e-5 and result["own_grad_norm"] < 2e-5
    for arm in ARMS[1:]:
        refs = []
        for fn in (fast.full, fast.forward):
            m.zero_grad(set_to_none=True)
            z = view(m, x, 0, fn)
            v = loss(z, a, arm)
            v.mean().backward()
            refs.append((z.detach(), v.detach(), tr.vectors(m, True)))
        (s, u, g), (t, w, h) = refs
        fast.validate(s, t)
        assert (loss(t, a, "Pair") >= loss(t, a, "Interaction") - 2e-6).all()
        diff = (g - h).norm() / g.norm()
        assert diff < 1e-4
        result.update(
            {
                arm + "_score": (s - t).abs().max().item(),
                arm + "_loss": (u - w).abs().max().item(),
                arm + "_grad_rel": float(diff),
            }
        )
    return result


def ordinary(net, src, step, seed):
    assert not any(m.training for m in net.modules()) and torch.is_grad_enabled()
    return tr.native(net, src, None, step, seed)


def fingerprint(m):
    return sha256(tr.vectors(m, True).cpu().numpy().tobytes()).hexdigest()


def calibrate(c):
    started = monotonic()
    path = c.base / "calibration.json"
    assert not path.exists()
    m = initial(c)
    src = source(c)
    banks = batches(c)
    scales = []
    panels = []
    checks = []
    for d, b in zip(c.sources, banks, strict=True):
        x = tensor(b[:64, :2]).flatten(0, 1)
        with torch.no_grad():
            s = torch.cat([m.score(y) for y in x.split(16)])
            a = max(1e-6, s.std().item())
            scales.append(a)
            panels.append(x[32:48])
        checks.append(dict(source=NAMES[d], scale=a, **check(m, tensor(b[:2]), a)))
    rows = []
    for step in range(8):
        m.zero_grad(set_to_none=True)
        vals = ordinary(m, src, step, c.seed)
        g = tr.vectors(m, True)
        if step == 0:
            first = vals
            first_grad = fingerprint(m)
        for arm in ARMS[1:]:
            m.zero_grad(set_to_none=True)
            u, q = aux(m, arm, banks, step, scales, 1.0)
            v = tr.vectors(m, True)
            norms = group_grads(m)
            assert all(t > 0 for t in norms.values())
            rows.append(
                dict(
                    step=step,
                    arm=arm,
                    loss=u.item(),
                    D=q.item(),
                    normal=g.norm().item(),
                    auxiliary=v.norm().item(),
                    ratio=float(g.norm() / (v.norm() + 1e-12)),
                    cos=float(F.cosine_similarity(g, v, dim=0)),
                    **norms,
                )
            )
    weights = {
        a: float(np.median([v["ratio"] for v in rows if v["arm"] == a]))
        for a in ARMS[1:]
    }
    weights["Normal"] = 0.0
    effects = []
    for arm in ARMS:
        net = initial(c)
        opt = tr.optimizer(net)
        assert not opt.state and torch.equal(tr.vectors(net), tr.vectors(m))
        val = ordinary(net, src, 0, c.seed)
        normal_diff = max(abs(val[k] - first[k]) for k in first)
        assert normal_diff < 1e-6 and first_grad == fingerprint(net)
        if arm != "Normal":
            aux(net, arm, banks, 0, scales, weights[arm])
        g = float(
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
        )
        opt.step()
        with torch.no_grad():
            s = torch.cat([net.score(x) for x in panels])
            w = tr.vectors(net)
            if arm == "Normal":
                ref, base = s, w
            effect = dict(
                arm=arm,
                weight=weights[arm],
                normal_max_difference=normal_diff,
                gradient_hash=first_grad,
                preclip=g,
                update=(w - tr.vectors(m)).norm().item(),
                update_vs_normal=(w - base).norm().item(),
                function_mae_vs_normal=(s - ref).abs().mean().item(),
            )
            if arm != "Normal":
                assert (
                    effect["update_vs_normal"] > 0
                    and effect["function_mae_vs_normal"] > 0
                )
            effects.append(effect)
    fixed = dict(
        kind=c.kind,
        seed=c.seed,
        parent=c.parent["sha256"],
        plan=c.parent["plan"],
        registered=digest(PLAN),
        code=E.CODE_SHA,
        steps=2000,
        weights=weights,
        scale=scales,
        first=first,
        probes=rows,
        checks=checks,
        additive=additive_check(),
        effects=effects,
        bank=[digest(folder(d, "fit") / "done.json") for d in c.sources],
        parameters=sum(p.numel() for p in m.parameters()),
        seconds=monotonic() - started,
    )
    write(path, fixed)
    print(c.kind, c.seed, scales, weights, checks, effects, flush=True)


def train(c):
    path = c.base / "calibration.json"
    fixed = info(path)
    assert fixed["parent"] == c.parent["sha256"] and fixed["registered"] == digest(PLAN)
    assert fixed["code"] == E.CODE_SHA and fixed["bank"] == [
        digest(folder(d, "fit") / "done.json") for d in c.sources
    ]
    src = source(c)
    m = initial(c)
    opt = tr.optimizer(m)
    assert not opt.state
    weight = fixed["weights"][c.arm]
    banks = batches(c) if weight else []
    assert (weight > 0) == (c.arm != "Normal")
    c.work.mkdir(exist_ok=False)
    start = monotonic()
    with (c.work / "curve.jsonl").open("x") as log:
        for step in range(CFG["normal_steps"]):
            opt.zero_grad(set_to_none=True)
            row = ordinary(m, src, step, c.seed)
            if step == 0:
                first_grad = fingerprint(m)
                assert first_grad == fixed["effects"][0]["gradient_hash"]
                assert max(abs(row[k] - v) for k, v in fixed["first"].items()) < 1e-6
            if weight:
                u = aux(m, c.arm, banks, step, fixed["scale"], weight)
            grad = float(
                torch.nn.utils.clip_grad_norm_(
                    m.parameters(), 1.0, error_if_nonfinite=True
                )
            )
            opt.step()
            if step == 0 or (step + 1) % 100 == 0:
                if weight:
                    row.update(loss=float(u[0]), D=float(u[1]))
                row.update(step=step + 1, grad=grad, seconds=monotonic() - start)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(c.tag, row, flush=True)
    meta = dict(
        kind=c.kind,
        seed=c.seed,
        objective=c.arm,
        parent=c.parent["sha256"],
        plan=c.parent["plan"],
        weight=weight,
        scale=fixed["scale"],
        first_grad=first_grad,
        config=digest(path),
        registered=digest(PLAN),
    )
    E.save(c.endpoint, m, opt, 2000, **meta)
    write(
        c.work / "done.json",
        dict(
            **meta,
            arm=c.arm,
            steps=2000,
            checkpoint=digest(c.endpoint),
            code=E.CODE_SHA,
            curve=digest(log.name),
            peak_bytes=torch.cuda.max_memory_allocated(),
            seconds=monotonic() - start,
            gpu=torch.cuda.get_device_name(),
        ),
    )


if __name__ == "__main__":
    kind, seed, name = sys.argv[1:]
    if name == "check":
        calibrate(Cell(kind, int(seed), "Normal"))
    else:
        train(Cell(kind, int(seed), name))
