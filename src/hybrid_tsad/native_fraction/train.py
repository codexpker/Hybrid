"""Normal-only fitting. Run from the research workspace root."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .model import FractionalDensity, nll
from ..unified_lag_source import source_data
from ..left_multisource import target_inputs
from ..left_smd_targets import normal_scaler, roles
from ..left_smd28_author import bindings

ROOT = Path("results/native_fraction_v1")
W = Path.cwd()
ARMS = ("adaptive", "time", "fourier", "fine", "immediate", "self", "isotropic")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normal_groups(domain):
    if domain == "source":
        return source_data(W)
    if domain in ("PSM", "SWAT"):
        x, k, _, _ = target_inputs(W, domain)
        return {"fit": [[x[:k]]], "select": [[x[k:]]]}
    fit, select = [], []
    for rec in bindings(W).values():
        x, sc = normal_scaler(W, rec, False)
        a = roles(rec)["scaler_fit"][1]
        b = roles(rec)["public_train"][1]
        fit.append(sc.transform(x[:a]))
        select.append(sc.transform(x[a:b]))
    return {"fit": [fit], "select": [select]}


def batches(groups, rng, count, hash_state=None):
    for records in groups:
        rows = []
        for _ in range(count):
            j = int(rng.integers(len(records)))
            i = int(rng.integers(len(records[j]) - 71))
            rows.append(records[j][i : i + 72])
            if hash_state is not None:
                hash_state.update(np.array([j, i], dtype="<i8").tobytes())
        yield torch.from_numpy(np.stack(rows).astype("float32")).cuda()


def verify(model, example):
    a = torch.tensor([0.0, 1.0], device="cuda")
    re, im = model.transform(a)
    dft = torch.fft.fft(torch.eye(8, device="cuda"), norm="ortho")
    err0 = (re[0] - torch.eye(8, device="cuda")).abs().max().item()
    err1 = (torch.complex(re[1], im[1]) - dft).abs().max().item()
    assert max(err0, err1) < 2e-5, (err0, err1)
    h = example[:4, :64].transpose(1, 2)
    mu, s, p, o = model.distribution(h)
    torch.testing.assert_close(
        model.distribution(h.flip(1))[0].flip(1), mu, atol=1e-4, rtol=1e-4
    )
    changed = example[:4].clone()
    changed[:, 64:] += 13
    torch.testing.assert_close(
        mu, model.distribution(changed[:, :64].transpose(1, 2))[0], rtol=0, atol=0
    )
    feat, _ = model(example[:4])
    nll(feat).mean().backward()
    grads = [
        v.grad.norm().item() for v in model.order.parameters() if v.grad is not None
    ]
    assert all(np.isfinite(grads))
    if model.arm not in ("time", "fourier"):
        assert sum(grads) > 0
    model.zero_grad(set_to_none=True)
    return dict(
        identity_error=err0,
        fourier_error=err1,
        min_eigenvalue=torch.linalg.eigvalsh(p).min().item(),
        order_grad_norms=grads,
        parameters=sum(v.numel() for v in model.parameters()),
    )


def fit(
    groups,
    arm,
    seed,
    domain="source",
    init="fresh",
    *,
    root=ROOT,
    variant=None,
    options=None,
    model_factory=FractionalDensity,
    initialize_reference=None,
):
    identity = variant or arm
    out = root / "models" / domain / f"{identity}_{seed}_{init}"
    if (out / "receipt.json").is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    tic = time.monotonic()
    torch.manual_seed(seed)
    model = model_factory(arm, **(options or {})).cuda()
    parent = None
    if init == "source":
        f = root / "models/source" / f"{identity}_{seed}_fresh" / "selected.pt"
        parent = digest(f)
        model.load_state_dict(torch.load(f, weights_only=True))
    if initialize_reference is not None:
        initialize_reference(model, groups["fit"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    valid = list(batches(groups["select"], np.random.default_rng(88201), 64))
    if variant and domain == "SMD":
        gen = np.random.default_rng(88201)
        valid = [next(batches([[record]], gen, 8)) for record in groups["select"][0]]
    checks = verify(model, valid[0])
    rng = np.random.default_rng(seed)
    fingerprint = hashlib.sha256()
    steps = 480 if domain == "source" else 240
    curve = []
    best = float("inf")
    for step in range(steps + 1):
        if step % 80 == 0:
            with torch.no_grad():
                rows = [model(x) for x in valid]
                loss = np.mean([float(nll(row).mean()) for row, _ in rows])
                curve.append(
                    [step, loss, float(torch.cat([a for _, a in rows]).mean())]
                )
            if loss < best:
                best = float(loss)
                torch.save(model.state_dict(), out / "selected.pt")
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        for pg in opt.param_groups:
            pg["lr"] = 0.001 * min(1, (step + 1) / (steps // 10))
        for batch in batches(groups["fit"], rng, 32 // len(groups["fit"]), fingerprint):
            (nll(model(batch)[0]).mean() / len(groups["fit"])).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
        opt.step()
    if variant:
        torch.save(model.state_dict(), out / "final.pt")
    torch.cuda.synchronize()
    write(
        out / "receipt.json",
        dict(
            domain=domain,
            arm=arm,
            variant=identity,
            options=options or {},
            seed=seed,
            init=init,
            parent=parent,
            steps=steps,
            curve=curve,
            checks=checks,
            selected=min(curve, key=lambda row: row[1])[0],
            plan=fingerprint.hexdigest(),
            sha256=digest(out / "selected.pt"),
            seconds=time.monotonic() - tic,
        ),
    )
    print(domain, arm, seed, init, curve, flush=True)


if __name__ == "__main__":
    domain = sys.argv[1]
    groups = normal_groups(domain)
    for spec in sys.argv[2:]:
        arm, seed, init = spec.split(":")
        fit(groups, arm, int(seed), domain, init)
