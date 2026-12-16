"""One auxiliary objective on D. All model masks, weights and scores are native."""

import json
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from . import engine as E
from .data import Source, Target, write, digest
from .innovation_train import load
from .innovation_mechanism import network
from .model import evaluation_masks
from .correspondence_data import batches, generated
from .correspondence_predict import ROOT, Z, checkpoint, validate, forward, full


def initial(kind, seed=2025, root=ROOT):
    E.configure(44000 + seed)
    if seed != 2025:
        assert kind == "real" and seed in (2026, 2027) and root != ROOT
        folder = root / "Z"
        info = json.loads((folder / "done.json").read_text())
        path = folder / "selected.pt"
        assert (
            info["seed"] == seed
            and info["arm"] == "D"
            and digest(path) == info["selected_sha"]
        )
        return load(path)[0], info["selected_sha"]
    assert root == ROOT
    if kind == "real":
        assert (
            digest(Z)
            == "5a9e3774557e07de713b994682d59b4f7525718733d13093091e9d530b1f55d1"
        )
        return load(Z)[0], digest(Z)
    return network("D", 2025)


def optimizer(m):
    return torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)


def native(m, source, target, step, seed=2025):
    torch.manual_seed(seed * 1000000 + step * 10)
    values = {}
    if source is None:
        x = np.stack(
            [generated(87300000 + step * 12 + i, i % 6)[192:384] for i in range(12)]
        )
        values["normal"] = E.fit_batch(
            m, torch.as_tensor(x, device="cuda"), 1.0, 4, eval_training=True
        )
    else:
        src, plan = source
        if target is not None:
            values["target"] = E.fit_batch(
                m, target.get(target.plan["u"][step]), 1.0, 4, eval_training=True
            )
        for d in range(2):
            torch.manual_seed(seed * 1000000 + step * 10 + d + 1)
            x = src.windows(d, plan[f"id{d}"][step], plan[f"end{d}"][step])
            values[f"source{d}"] = E.fit_batch(
                m, torch.as_tensor(x, device="cuda"), 0.5, 4, eval_training=True
            )
    return values


def auxiliary(m, x, y, ix, a):
    z = torch.cat([x.flatten(0, 1), y.flatten(0, 1)])
    h = evaluation_masks(z.size(-1), z.device)[ix].expand(len(z), -1, -1)
    s = forward(m, z, h)[0]
    clean, proxy = s.chunk(2)
    return F.softplus(1 + (clean[:, None] - proxy[None, :]) / a).mean(), (
        proxy - clean
    ).mean()


def aux_grad(m, items, ix, scales, weight):
    logs = []
    for d, (x, y) in enumerate(items):
        loss, gap = auxiliary(m, x, y, ix, scales[d])
        (loss * (weight / len(items))).backward()
        logs.append([loss.item(), gap.item()])
    return logs


def vectors(m, grad=False):
    return torch.cat(
        [
            (
                (p.grad if p.grad is not None else torch.zeros_like(p))
                if grad
                else p.detach()
            ).flatten()
            for p in m.parameters()
        ]
    )


def check_base(m, source, sha, netsha):
    for mode in ["S", "U"]:
        parent = checkpoint("Base" + mode)
        meta = json.loads((parent.parent / "done.json").read_text())
        assert (
            meta["parent"] == netsha
            and meta["plan"] == sha
            and meta["steps"] == 2000
            and meta["checkpoint"] == digest(parent)
        )
        assert meta["update_rule"] == "all" and meta["mode"] == mode
        ck = torch.load(
            parent.parent / "initial.pt", map_location="cpu", weights_only=False
        )
        assert ck["step"] == 0 and ck["optimizer"] == optimizer(m).state_dict()
        for k, v in m.state_dict().items():
            assert torch.equal(v.cpu(), ck["model"][k])
        m.zero_grad(set_to_none=True)
        results = native(m, source, Target("PSM") if mode == "U" else None, 0)
        results["grad"] = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        ref = json.loads((parent.parent / "curve.jsonl").read_text().splitlines()[0])
        for k, v in results.items():
            np.testing.assert_allclose(v, ref[k], rtol=1e-5, atol=1e-6)
        yield dict(mode=mode, **results, checkpoint=digest(parent))


def pools(kind, n):
    return [batches(kind, "fit", d, n) for d in range(2 if kind == "real" else 1)]


def calibrate(kind, seed=2025, root=ROOT, *, init=initial):
    m, netsha = init(kind, seed, root)
    src = Source()
    plan, sha = src.schedule(seed, "adapt", 2000, 8)
    source = (src, plan) if kind == "real" else None
    receipt = (
        list(check_base(m, source, sha, netsha))
        if source and seed == 2025 and root == ROOT
        else []
    )
    scales = []
    panel = []
    for it in pools(kind, 64):
        x = torch.as_tensor(next(it)[0], device="cuda").flatten(0, 1)
        with torch.no_grad():
            scores = torch.cat([m.score(y) for y in x.split(16)])
            scales.append(max(1e-6, scores.std().item()))
            panel.append(x[32:48])
        z = x[:4]
        h = evaluation_masks(z.size(2), z.device)[0].expand(4, -1, -1)
        gs = []
        for fn in [full, forward]:
            m.zero_grad(set_to_none=True)
            out = fn(m, z, h)[0]
            out.mean().backward()
            gs.append((out.detach(), vectors(m, True)))
        validate(gs[0][0], gs[1][0])
        assert (gs[0][1] - gs[1][1]).norm() < gs[0][1].norm() * 1e-4
    probes = []
    pools_ = pools(kind, 2)
    names = ["Relation", "Generic"] if source or init is not initial else ["Relation"]
    for step, blocks in enumerate(zip(*pools_)):
        data = [[torch.as_tensor(x, device="cuda") for x in b] for b in blocks]
        m.zero_grad(set_to_none=True)
        native(m, source, None, step, seed)
        g = vectors(m, True)
        row = dict(step=step, normal=g.norm().item())
        for i, name in enumerate(names):
            m.zero_grad(set_to_none=True)
            aux_grad(m, [(b[0], b[i + 1]) for b in data], step % 5, scales, 1.0)
            q = vectors(m, True)
            row[name] = q.norm().item()
            row[name + "_ratio"] = float(g.norm() / (q.norm() + 1e-12))
            row[name + "_cos"] = float(F.cosine_similarity(g, q, dim=0))
        probes.append(row)
        if step == 7:
            break
    coeff = {
        name: float(np.median([v[name + "_ratio"] for v in probes])) for name in names
    }
    effects = []
    data_ = [next(it) for it in pools(kind, 2)]
    for i, name in enumerate(["Base"] + names):
        model, _ = init(kind, seed, root)
        opt = optimizer(model)
        native(model, source, None, 0, seed)
        if i:
            aux_grad(
                model,
                [
                    (
                        torch.as_tensor(b[0], device="cuda"),
                        torch.as_tensor(b[i], device="cuda"),
                    )
                    for b in data_
                ],
                0,
                scales,
                coeff[name],
            )
        g = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
        )
        opt.step()
        with torch.no_grad():
            s = torch.cat([model.score(x) for x in panel])
            w = vectors(model)
            if i == 0:
                base, ref = w, s
            effects.append(
                dict(
                    name=name,
                    pre_clip=g,
                    step=(w - vectors(m)).norm().item(),
                    difference=(w - base).norm().item(),
                    function_mae=(s - ref).abs().mean().item(),
                )
            )
            if i:
                assert effects[-1]["function_mae"] > 0 and effects[-1]["difference"] > 0
    write(
        root / kind / "fixed.json",
        dict(
            scale=scales,
            weight=coeff,
            probes=probes,
            checks=receipt,
            effects=effects,
            parent=netsha,
            plan=sha if source else "87300000+12*step+i",
            params=sum(v.numel() for v in m.parameters() if v.requires_grad),
        ),
    )
    print(scales, coeff, effects, flush=True)


def run(tag, seed=2025, root=ROOT, *, init=initial, mixed=None, snapshots=()):
    kind = "syn" if tag.startswith("Syn") else "real"
    mode = tag[-1] if kind == "real" else None
    name = tag[:-1] if mode else tag[3:]
    assert (
        (
            kind == "real"
            and (
                tag in ("RelationS", "RelationU", "GenericS", "GenericU")
                or (seed != 2025 and tag in ("BaseS", "BaseU"))
                # Explicit paired initialization also permits a non-legacy 2025 BaseS.
                or (tag == "BaseS" and init is not initial)
            )
        )
        or tag in ("SynBase", "SynRelation")
        or (tag == "SynGeneric" and init is not initial)
    )
    config = json.loads((root / kind / "fixed.json").read_text())
    m, netsha = init(kind, seed, root)
    assert config["parent"] == netsha
    opt = optimizer(m)
    assert not opt.state
    dest = root / tag
    dest.mkdir(exist_ok=True)
    assert not (dest / "final.pt").exists()
    assert mixed is None or mode == "U"
    target = mixed if mixed is not None else (Target("PSM") if mode == "U" else None)
    source = None
    if mode:
        src = Source()
        plan, sha = src.schedule(seed, "adapt", 2000, 8)
        assert config["plan"] == sha
        source = (src, plan)
    coef = config["weight"].get(name, 0.0)
    index = {"Relation": 1, "Generic": 2, "Base": 0}[name]
    pool = pools(kind, 2)
    start = time.monotonic()
    for step in range(2000):
        m.eval()
        opt.zero_grad(set_to_none=True)
        row = native(m, source, target, step, seed)
        if index:
            blocks = [next(it) for it in pool]
            rows = aux_grad(
                m,
                [
                    (
                        torch.as_tensor(b[0], device="cuda"),
                        torch.as_tensor(b[index], device="cuda"),
                    )
                    for b in blocks
                ],
                step % 5,
                config["scale"],
                coef,
            )
            row.update(aux=rows)
        grad = float(
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        )
        opt.step()
        if step + 1 in snapshots:
            E.save(dest / f"step{step + 1}.pt", m, opt, step + 1, parent=netsha)
        if step == 0 or (step + 1) % 100 == 0:
            row.update(step=step + 1, grad=grad, seconds=time.monotonic() - start)
            with open(dest / "curve.jsonl", "a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            print(tag, row, flush=True)
    meta = dict(
        tag=tag,
        seed=seed,
        scale=config["scale"],
        weight=coef,
        plan=config["plan"],
        parent=netsha,
        config=digest(root / kind / "fixed.json"),
        pairs=[digest(ROOT / kind / f"fit{d}.npz") for d in range(len(pool))]
        if index
        else [],
        target=target.identity["plan"] if target else None,
    )
    E.save(dest / "final.pt", m, opt, 2000, **meta)
    write(
        dest / "done.json",
        dict(
            **meta,
            checkpoint=digest(dest / "final.pt"),
            seconds=time.monotonic() - start,
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate(sys.argv[2])
    else:
        run(sys.argv[1])
