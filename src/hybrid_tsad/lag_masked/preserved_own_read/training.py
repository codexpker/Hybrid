"""G initialization, shared open-peer gradient calibration, and matched N + DN updates."""

from hashlib import sha256
from time import monotonic
import sys
import json
import numpy as np
import torch
from torch.nn import functional as F
from ..conditional_denoising import training as dn
from ..visibility_generic.training import FullPeers
from ..balanced_interaction.design import ARCHIVE, digest, info
from ..data import Source, write, Target
from ..innovation_model import Joint
from ..time_visibility import score
from .design import parent, group, active, READ, ROOT, ARMS


def initialize(seed, arm):
    dn.tr.E.configure(44000 + seed)
    ref = parent(ARCHIVE, seed)
    assert digest(ref["path"]) == ref["checkpoint"]
    ck = torch.load(ref["path"], map_location="cpu", weights_only=True)
    assert (ck["model_type"], ck["seed"], ck["step"]) == ("innovation_C", seed, 2000)
    assert ck["weight"] == float(ref["weight"]) and ck["plan"] == ref["plan"]
    assert ck["pairs"] == [
        digest(dn.tr.ROOT / "real" / f"fit{i}.npz") for i in range(2)
    ]
    m = FullPeers("C")
    m.load_state_dict(ck["model"])
    m.cuda().eval()
    for k, p in m.named_parameters():
        p.requires_grad_(active(k, arm))
    assert sum(p.numel() for k, p in m.named_parameters() if group(k) in READ) == 8345
    return m


def source(seed):
    s = Source()
    plan, h = s.schedule(seed, "adapt", 2000, 8)
    assert h == parent(ARCHIVE, seed)["plan"]
    return s, plan


def grads(m):
    return torch.cat(
        [p.grad.flatten() for k, p in m.named_parameters() if group(k) in READ]
    )


def signature(m, arm):
    h = sha256()
    for k, p in sorted([*m.named_parameters(), *m.named_buffers()]):
        if k in dict(m.named_buffers()) or not active(k, arm):
            h.update(
                k.encode() + b"\0" + p.detach().cpu().contiguous().numpy().tobytes()
            )
    return h.hexdigest()


def samples(items):
    a, z, _ = items[0]
    target = Target("PSM")
    lo = target.panels["public"][0]
    return {"normal": a, "edited": z, "PSM": target.get(np.arange(lo, lo + 3))}


@torch.no_grad()
def functions(m, x):
    masks = score.evaluation_masks(x.size(-1), x.device)
    own = []
    for h in masks:
        mask = h.expand(len(x), -1, -1)
        rec = Joint.forward(m, x, mask, loss=False, diagnose=True)["own"][:, :, -1]
        own.append(rec)
    patches = torch.stack(own)
    obs = x.mT[..., -16:]
    emb = m.encoder.patch_embedding
    scores = (
        (patches[..., -1] - obs[..., -1]).abs()
        + 1
        - F.cosine_similarity(emb(obs), emb(patches), dim=-1, eps=1e-8)
    ).mean((0, 2))
    formal = score.evidence(m, x, masks, True)
    err = (obs[..., -1] - patches[..., -1].mean(0)).abs().mean(1)
    torch.testing.assert_close(formal[:, 1], err, atol=2e-5, rtol=2e-5)
    return (*patches, patches.mean(0), err, scores, formal[:, 0])


def check_functions(m, data, ref, freeze):
    rows = []
    for name, x in data.items():
        out = functions(m, x)
        keys = [f"h{j}" for j in range(5)] + [
            "mean_patch",
            "own",
            "own_score",
            "joint_score",
        ]
        row = {
            k: float((a - b).abs().max())
            for k, a, b in zip(keys, out, ref[name], strict=True)
        }
        if freeze:
            for a, b in zip(out[:-1], ref[name][:-1], strict=True):
                torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        rows.append(dict(panel=name, **row))
    return rows


def config_path(seed):
    return ROOT / "calibration" / f"{seed}.json"


def prepare(seed):
    t = monotonic()
    path = config_path(seed)
    assert not path.exists()
    a, b = (initialize(seed, arm) for arm in ARMS[2:])
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k])
    names = [
        dict(
            name=k,
            n=p.numel(),
            group=group(k),
            all=p.requires_grad,
            read=dict(b.named_parameters())[k].requires_grad,
        )
        for k, p in a.named_parameters()
    ]
    src = source(seed)
    stream = dn.inputs(dn.Cell("real", seed, "Normal"))
    probes = []
    verify = {}
    for step in range(8):
        _, items = next(stream)
        if not step:
            data = samples(items)
            for k, x in data.items():
                u = functions(a, x)
                v = functions(b, x)
                for i, j in zip(u, v, strict=True):
                    torch.testing.assert_close(i, j, atol=2e-5, rtol=2e-5)
                verify[k + "_initial"] = max(
                    float((i - j).abs().max()) for i, j in zip(u, v, strict=True)
                )
                masks = score.evaluation_masks(x.size(-1), x.device)
                with torch.no_grad():
                    full = torch.stack(
                        [
                            a(x, h.expand(len(x), -1, -1), loss=False)["score"]
                            for h in masks
                        ]
                    ).mean(0)[:, None]
                    verify[k] = float((u[-1] - full[:, 0]).abs().max())
                    torch.testing.assert_close(u[-1], full[:, 0], atol=2e-5, rtol=2e-5)
        vectors = []
        for task in ["N", "DN"]:
            for m in [a, b] if not step else [a]:
                m.zero_grad(set_to_none=True)
                loss = (
                    dn.normal.ordinary(m, src, step, seed)
                    if task == "N"
                    else dn.auxiliary(m, items, step, 1.0, True)
                )
                assert all(
                    p.grad is None for p in m.parameters() if not p.requires_grad
                )
                if m is a:
                    vectors.append(dn.tr.vectors(m, True))
                    if not step:
                        first = loss
                        g = grads(m)
                else:
                    first_rows = first if isinstance(first, list) else [first]
                    loss_rows = loss if isinstance(loss, list) else [loss]
                    err = max(
                        abs(x[k] - y[k])
                        for x, y in zip(first_rows, loss_rows, strict=True)
                        for k in x
                    )
                    assert err < 2e-5
                    other = grads(m)
                    rel = float((g - other).norm() / g.norm())
                    assert rel < 1e-4 and g.norm() > 0
                    verify[task] = dict(
                        loss=first,
                        loss_error=err,
                        relative=rel,
                        norm=float(g.norm()),
                        max=float((g - other).abs().max()),
                    )
        g, q = vectors
        probes.append(
            dict(
                step=step,
                normal=float(g.norm()),
                unit=float(q.norm()),
                ratio=float(g.norm() / (q.norm() + 1e-12)),
                cos=float(F.cosine_similarity(g, q, dim=0)),
            )
        )
    weight = float(np.median([z["ratio"] for z in probes]))
    assert np.isfinite(weight) and weight > 0
    write(
        path,
        dict(
            weight=weight,
            probes=probes,
            checks=verify,
            params=names,
            seconds=monotonic() - t,
            seed=seed,
            parent=parent(ARCHIVE, seed)["checkpoint"],
            code=dn.tr.E.CODE_SHA,
        ),
    )
    print(seed, weight, verify, flush=True)


def train(seed, arm):
    path = config_path(seed)
    cfg = info(path)
    ref = parent(ARCHIVE, seed)
    assert (
        cfg["seed"] == seed
        and cfg["parent"] == ref["checkpoint"]
        and cfg["code"] == dn.tr.E.CODE_SHA
    )
    dest = ROOT / "train" / str(seed) / arm
    src = source(seed)
    m = initialize(seed, arm)
    frozen = signature(m, arm)
    initial = {
        k: p.detach().clone() for k, p in m.named_parameters() if p.requires_grad
    }
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    assert not opt.state
    stream = dn.inputs(dn.Cell("real", seed, "Normal"))
    fingerprint = sha256()
    norms = []
    checks = []
    start = monotonic()
    dest.mkdir(exist_ok=False, parents=True)
    with (dest / "curve.jsonl").open("x") as log:
        for step in range(2000):
            blocks, items = next(stream)
            for b in blocks:
                for j in (0, 2):
                    fingerprint.update(b[j].tobytes())
            if not step:
                data = samples(items)
                baseline = {k: functions(m, x) for k, x in data.items()}
            opt.zero_grad(set_to_none=True)
            row = dn.normal.ordinary(m, src, step, seed)
            record = step == 0 or (step + 1) % 100 == 0
            if record:
                g = dn.tr.vectors(m, True)
            aux = dn.auxiliary(m, items, step, cfg["weight"], record)
            if not step:
                for x, y in zip(
                    [row, *aux],
                    [cfg["checks"]["N"]["loss"], *cfg["checks"]["DN"]["loss"]],
                    strict=True,
                ):
                    for key in x:
                        np.testing.assert_allclose(x[key], y[key], atol=2e-5, rtol=2e-5)
            if record:
                assert all(
                    p.grad is None for p in m.parameters() if not p.requires_grad
                )
                q = dn.tr.vectors(m, True) - g
                row.update(
                    normal_grad=float(g.norm()),
                    aux_grad=float(q.norm()),
                    read_grad=float(grads(m).norm()),
                    relative=float(q.norm() / g.norm()),
                    cos=float(F.cosine_similarity(g, q, dim=0)),
                )
            grad = float(
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            )
            opt.step()
            norms.append(grad)
            if record:
                row.update(
                    step=step + 1, grad=grad, aux=aux, seconds=monotonic() - start
                )
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(seed, arm, step + 1, grad, row["seconds"], flush=True)
            if step + 1 in (1, 1000, 2000):
                fixed = signature(m, arm)
                assert fixed == frozen
                changes = {}
                for k, p in m.named_parameters():
                    if k in initial:
                        z = group(k)
                        changes[z] = changes.get(z, 0.0) + float(
                            (p.detach() - initial[k]).square().sum()
                        )
                changes = {k: v**0.5 for k, v in changes.items()}
                assert all(v > 0 for v in changes.values())
                for report in check_functions(m, data, baseline, arm == "DN-Read"):
                    checks.append(
                        dict(
                            step=step + 1,
                            before=frozen,
                            after=fixed,
                            **report,
                            **{"delta_" + k: v for k, v in changes.items()},
                        )
                    )
                write(dest / "checks.json", checks)
    old = next(
        z for z in dn.PLAN["parents"] if z["kind"] == "real" and int(z["seed"]) == seed
    )
    assert fingerprint.hexdigest() == old["stream"] and ref["plan"] == old["plan"]
    meta = dict(
        kind="real",
        seed=seed,
        condition=arm,
        objective="DN",
        parent=cfg["parent"],
        plan=ref["plan"],
        peer_information="complete",
        weight=cfg["weight"],
        stream=fingerprint.hexdigest(),
        config=digest(path),
    )
    end = dest / "final.pt"
    dn.tr.E.save(end, m, opt, 2000, **meta)
    write(
        dest / "done.json",
        dict(
            **meta,
            steps=2000,
            checkpoint=digest(end),
            path=end.as_posix(),
            curve=digest(log.name),
            seconds=monotonic() - start,
            peak=torch.cuda.max_memory_allocated(),
            clipped=int((np.array(norms) > 1).sum()),
            median=float(np.median(norms)),
            p95=float(np.quantile(norms, 0.95)),
            code=dn.tr.E.CODE_SHA,
            active=sum(p.numel() for p in params),
            mean_clip=float(np.minimum(1, 1 / (np.array(norms) + 1e-6)).mean()),
        ),
    )


if __name__ == "__main__":
    seed = int(sys.argv[1])
    if sys.argv[2] == "prepare":
        prepare(seed)
    else:
        train(seed, sys.argv[2])
