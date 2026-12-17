"""Identical DN-Read schedule. Only auxiliary prediction and peer cache use X."""

from hashlib import sha256
from time import monotonic
import json
import sys
import numpy as np
import torch
from ..preserved_own_read import training as base
from ..conditional_denoising import training as dn
from ..data import write
from .design import ARM, ROOT, POLICY, PARENTS, CAL, CODE, FLOW


def meta(seed, smoke):
    path = base.config_path(seed)
    cfg = base.info(path)
    assert (base.digest(path), cfg["weight"]) == CAL[seed]
    assert (cfg["parent"], cfg["code"], cfg["seed"]) == (PARENTS[seed], CODE, seed)
    ref = base.parent(base.ARCHIVE, seed)
    return dict(
        kind="real",
        seed=seed,
        condition=ARM,
        objective="clean_aux",
        parameter_policy=POLICY,
        auxiliary_input="clean",
        peer_information="complete",
        run_kind="smoke" if smoke else "formal",
        weight=cfg["weight"],
        parent=cfg["parent"],
        plan=ref["plan"],
        config=base.digest(path),
        calibration_code=CODE,
    ), cfg["checks"]["N"]["loss"]


def clean_aux(m, items, step, weight, record):
    # The existing helper calls predict(m, x, h), rebuilding cache_last from x.
    rows = dn.auxiliary(
        m, [(x, x, which) for x, _, which in items], step, weight, record
    )
    return [
        dict(domain=a["domain"], all=a["all"], selected=a["edited"], other=a["peer"])
        for a in rows
    ]


def check_fast(m, items):
    results = []
    for i, (x, _, _) in enumerate(items):
        h = dn.tr.evaluation_masks(x.size(-1), x.device)[0].expand(len(x), -1, -1)
        m.zero_grad(set_to_none=True)
        y = dn.opened(m, x, h)["reconstruction"][:, :, -1]
        full = dn.loss(y, x)
        full.backward()
        g = base.grads(m)
        out = dn.predict(m, x, h)
        torch.testing.assert_close(out, y, atol=2e-5, rtol=2e-5)
        results.append(
            dict(
                domain=i,
                pred=float((out - y).detach().abs().max()),
                loss=full.item(),
                g=g,
            )
        )
    m.zero_grad(set_to_none=True)
    aux = clean_aux(m, items, 0, 1.0, True)
    g = sum(r.pop("g") for r in results) / len(items)
    for a, r in zip(aux, results, strict=True):
        r["loss_error"] = abs(a["all"] - r["loss"])
        assert np.isclose(a["all"], r["loss"], atol=2e-5, rtol=2e-5)
    relative = float((base.grads(m) - g).norm() / g.norm())
    assert relative < 1e-4 and g.norm() > 0
    assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
    m.zero_grad(set_to_none=True)
    return dict(domains=results, relative=relative, grad=g.norm().item())


def load(path, key, device, smoke=False):
    assert base.digest(path) == key
    c = torch.load(path, map_location="cpu", weights_only=True)
    s = c["seed"]
    assert (
        c["model_type"],
        c["condition"],
        c["objective"],
        c["parameter_policy"],
        c["kind"],
    ) == ("innovation_C", ARM, "clean_aux", POLICY, "real")
    assert (c["run_kind"], c["step"]) == (("smoke", 1) if smoke else ("formal", 2000))
    assert c["parent"] == PARENTS[s] and (c["config"], c["weight"]) == CAL[s]
    assert (
        c["peer_information"] == "complete"
        and c["auxiliary_input"] == "clean"
        and c["calibration_code"] == CODE
    )
    assert smoke or c["stream"] == FLOW
    m = base.Joint("C")
    m.load_state_dict(c["model"])
    assert base.signature(m, POLICY) == c["frozen"]
    return m.to(device).eval()


def train(seed, smoke):
    start = monotonic()
    metadata, first = meta(seed, smoke)
    count = 1 if smoke else 2000
    dst = ROOT / "smoke" if smoke else ROOT / "train" / str(seed) / ARM
    if not smoke:
        assert base.info(ROOT / "smoke/reloaded.json")["ok"]
    dst.mkdir(parents=True, exist_ok=False)
    src = base.source(seed)
    m = base.initialize(seed, POLICY)
    frozen = base.signature(m, POLICY)
    params = [p for p in m.parameters() if p.requires_grad]
    active = sum(p.numel() for p in params)
    assert active == 8345 and not m.training
    init = torch.cat([p.detach().flatten() for p in params])
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    assert not opt.state
    stream = dn.inputs(dn.Cell("real", seed, "Normal"))
    fingerprint = sha256()
    inputs = sha256()
    checks = []
    norms = []

    def verify(k):
        assert base.signature(m, POLICY) == frozen
        delta = float((torch.cat([p.detach().flatten() for p in params]) - init).norm())
        assert (delta > 0) == (k > 0)
        for rec in base.check_functions(m, data, baseline, True):
            checks.append(dict(step=k, frozen=frozen, delta=delta, **rec))
        write(dst / "checks.json", checks)

    with (dst / "curve.jsonl").open("x") as log:
        for step in range(count):
            blocks, items = next(stream)
            for b in blocks:
                for j in (0, 2):
                    fingerprint.update(b[j].tobytes())
                inputs.update(b[0].tobytes())
            if not step:
                data = base.samples(items)
                baseline = {k: base.functions(m, x) for k, x in data.items()}
                verify(0)
                if smoke:
                    write(dst / "fast.json", check_fast(m, items))
            record = not step or (step + 1) % 100 == 0
            opt.zero_grad(set_to_none=True)
            row = dn.normal.ordinary(m, src, step, seed)
            if not step:
                for key in row:
                    np.testing.assert_allclose(
                        row[key], first[key], rtol=2e-5, atol=2e-5
                    )
            if record:
                g = base.grads(m)
            aux = clean_aux(m, items, step, metadata["weight"], record)
            if record:
                assert all(
                    p.grad is None for p in m.parameters() if not p.requires_grad
                )
                q = base.grads(m) - g
                assert q.norm() > 0
                row.update(
                    normal_grad=g.norm().item(), aux_grad=q.norm().item(), aux=aux
                )
            norm = float(
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            )
            opt.step()
            norms.append(norm)
            if record:
                row.update(step=step + 1, grad=norm, seconds=monotonic() - start)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(seed, step + 1, row["seconds"], flush=True)
            if step + 1 in (1, 1000, 2000):
                verify(step + 1)
    assert smoke or fingerprint.hexdigest() == FLOW
    metadata.update(
        stream=fingerprint.hexdigest(), clean_stream=inputs.hexdigest(), frozen=frozen
    )
    if smoke:
        np.save(dst / "before.npy", base.functions(m, data["normal"])[-1].cpu().numpy())
        np.save(
            dst / "panel.npy",
            base.score.evidence(
                m,
                data["normal"],
                base.score.evaluation_masks(data["normal"].size(-1), "cuda"),
                True,
            )
            .detach()
            .cpu()
            .numpy(),
        )
    end = dst / "final.pt"
    dn.tr.E.save(end, m, opt, count, **metadata)
    write(
        dst / "done.json",
        dict(
            **metadata,
            steps=count,
            checkpoint=base.digest(end),
            path=end.as_posix(),
            curve=base.digest(log.name),
            seconds=monotonic() - start,
            peak=torch.cuda.max_memory_allocated(),
            clipped=sum(v > 1 for v in norms),
            active=active,
            code=dn.tr.E.CODE_SHA,
        ),
    )


@torch.no_grad()
def reload_smoke():
    dst = ROOT / "smoke"
    info = base.info(dst / "done.json")
    m = load(dst / "final.pt", info["checkpoint"], "cuda", True)
    _, items = next(dn.inputs(dn.Cell("real", 2025, "Normal")))
    x = items[0][0]
    out = (
        base.score.evidence(
            m, x, base.score.evaluation_masks(x.size(-1), x.device), True
        )
        .cpu()
        .numpy()
    )
    orig = np.load(dst / "panel.npy")
    np.testing.assert_allclose(out, orig, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(
        out[:, 0], np.load(dst / "before.npy"), rtol=2e-5, atol=2e-5
    )
    write(
        dst / "reloaded.json",
        dict(
            ok=True,
            errors=abs(out - orig).max(0).tolist(),
            checkpoint=info["checkpoint"],
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "reload":
        reload_smoke()
    else:
        train(int(sys.argv[2]), sys.argv[1] == "smoke")
