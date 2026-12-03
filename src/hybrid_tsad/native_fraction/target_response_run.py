"""Learner: shared replay, normal target diagnostic and matched target permissions."""

import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from .joint_trajectory import SEEDS
from .target_response import (
    OUT,
    PARAMS,
    features,
    structure,
    pack,
    prediction,
    score,
    penalty,
    replay,
)
from .normal_evidence import update, score as cal_score, influence, OUT as PREVIOUS
from .protected_eval import parent
from .train import ROOT, W, normal_groups, write, digest, bindings, normal_scaler, roles


def normal_data(task):
    if task in ("PSM", "SWAT"):
        d = normal_groups(task)
        return d["fit"][0][0], d["select"][0][0]
    rec = bindings(W)[task]
    x, sc = normal_scaler(W, rec, False)
    a = roles(rec)["scaler_fit"][1]
    b = roles(rec)["public_train"][1]
    return sc.transform(x[:a]), sc.transform(x[a:b])


def windows(data, ends):
    return data[
        torch.as_tensor(ends, device="cuda")[:, None]
        + torch.arange(-71, 1, device="cuda")
    ]


def gather(model, data, ends):
    return torch.cat(
        [
            features(model, windows(data, ends[i : i + 160]))
            for i in range(0, len(ends), 160)
        ]
    )


def fit(f, plan, seed, init, mode, legacy=False):
    banks, b, s = replay(seed, init)
    n = len(plan["u" if mode in ("U", "replay") else "copy"])
    path = torch.empty(n, 3 if legacy else PARAMS, device="cuda")
    if legacy:
        w, _ = update(f[..., :4].contiguous(), plan, seed, init, mode, path=path)
    else:
        w, _ = update(
            f,
            plan,
            seed,
            init,
            mode,
            source_pack=(banks, b, s),
            readout=score,
            parameters=PARAMS,
            regularizer=penalty,
            path=path,
        )
    return w, path


def audit(dst, f, ends, plan, weights, final, b, s, legacy):
    readout = cal_score if legacy else score
    if legacy:
        f = f[..., :4]
    # All 32,000 scheduled exposures, using their actual pre-update state.
    post = torch.cat((weights[1:], final[None]))
    outputs = {}
    fn = torch.func.vmap(torch.func.grad_and_value(lambda w, x: readout(x[None], w)[0]))
    for i in range(0, len(weights), 32):
        ix = torch.as_tensor(plan[i : i + 32], device="cuda")
        w = weights[i : i + len(ix), None].expand(-1, ix.size(1), -1)
        grad, val = fn(w.flatten(0, 1), f[ix].flatten(0, 1))
        grad = grad.reshape(*ix.shape, -1)
        val = val.reshape_as(ix)
        wt = influence(val, b, s)
        direction = (weights[i : i + len(ix)] - post[i : i + len(ix)])[:, None]
        cos = torch.nn.functional.cosine_similarity
        metrics = dict(
            loss=val,
            weight=wt,
            norm=grad.norm(dim=-1),
            cos_step=cos(grad, direction, dim=-1),
            cos_batch=cos(grad, grad.mean(1, True), dim=-1),
            grad=grad,
        )
        for k, v in metrics.items():
            outputs.setdefault(k, []).append(v.detach().cpu().numpy())
    np.savez_compressed(
        dst / ("legacy_influence.npz" if legacy else "expanded_influence.npz"),
        ends=ends[plan],
        pre_update=weights.cpu().numpy(),
        **{k: np.concatenate(v) for k, v in outputs.items()},
    )


@torch.no_grad()
def normal_panel(model, select, states):
    ends = np.arange(71, len(select), 72)
    ends = ends[np.linspace(0, len(ends) - 1, min(1024, len(ends)), dtype=int)]
    rows = []
    for i in range(0, len(ends), 128):
        x = windows(select, ends[i : i + 128])
        y = x[:, 64:].mT
        parts = structure(model, x)
        f = pack(parts)
        z = torch.zeros(PARAMS, device="cuda")
        ref = prediction(parts, y, z)[1]
        for mode, w in {"Z": z, **states}.items():
            _, mu = prediction(parts, y, w)
            e = y - mu
            level = e.mean(-1)
            shape = e - level[..., None]
            vals = dict(
                level_MAE=level.abs().mean(),
                level_MSE=level.square().mean(),
                response_MSE=shape.square().mean(),
                full_MSE=e.square().mean(),
                displacement_RMS2=(mu - ref).square().mean(),
                NLL=score(f, w).mean(),
            )
            rows.append(
                dict(
                    mode=mode, windows=len(x), **{k: float(v) for k, v in vals.items()}
                )
            )
    return rows


def run(task, seed, init):
    inp = ROOT / "inputs" / task
    cfg = json.loads((inp / "identity.json").read_text())
    if init == "random" and not cfg["eligible"]:
        return
    dst = OUT / "banks" / task / f"{seed}_{init}"
    model, sha = parent("protected", seed, init)
    if (dst / "receipt.json").exists():
        j = json.loads((dst / "receipt.json").read_text())
        assert (
            j["parent"] == sha
            and j["input"] == cfg
            and j["bank"] == digest(dst / "scores.npz")
        )
        return
    started = time.monotonic()
    dst.mkdir(parents=True, exist_ok=True)
    assert (
        digest(inp / "plan.npz") == cfg["plan"]
        and digest(inp / "numeric.npy") == cfg["numeric"]
    )
    data = torch.as_tensor(np.load(inp / "numeric.npy"), device="cuda")
    with np.load(inp / "plan.npz") as z:
        plan = dict(z)
    keys = (["u"] if init == "source" else []) + (
        ["copy", "positive", "negative"] if cfg["eligible"] else []
    )
    ends = np.unique(np.concatenate([plan[k].ravel() for k in keys]))
    f = gather(model, data, ends - cfg["origin"])
    for k in keys:
        plan[k] = np.searchsorted(ends, plan[k])
    states = {}
    modes = (
        (["U", "replay"] + (["F", "normal_support"] if cfg["eligible"] else []))
        if init == "source"
        else ["F"]
    )
    for mode in modes:
        w, path = fit(f, plan, seed, init, mode)
        states[mode] = w
        if mode == "U":
            _, b, s = replay(seed, init)
            audit(dst, f, ends, plan["u"], path, w, b, s, False)
            old, old_path = fit(f, plan, seed, init, mode, True)
            ref = json.loads(
                (
                    PREVIOUS / "banks" / task / f"normal_{seed}_source" / "receipt.json"
                ).read_text()
            )
            torch.testing.assert_close(
                old,
                torch.tensor(ref["weights"]["U"], device="cuda"),
                atol=2e-6,
                rtol=1e-5,
            )
            audit(dst, f, ends, plan["u"], old_path, old, b, s, True)
    del f
    if init == "source":
        fit_data, select = normal_data(task)
        train_ends = np.random.default_rng(92367).integers(
            71, len(fit_data), size=(2000, 16)
        )
        unique = np.unique(train_ends)
        train = torch.as_tensor(fit_data, device="cuda", dtype=torch.float32)
        f = gather(model, train, unique)
        states["N"], _ = fit(
            f, {"u": np.searchsorted(unique, train_ends)}, seed, init, "replay"
        )
        rows = normal_panel(
            model, torch.as_tensor(select, device="cuda", dtype=torch.float32), states
        )
        pd.DataFrame(rows).to_csv(dst / "normal.csv", index=False)
        del f, train
    trained = time.monotonic()
    a, b = cfg["panels"]["query"]
    scores = {k: [] for k in states}
    for j in range(a, b, 160):
        f = features(
            model, windows(data, np.arange(j, min(j + 160, b)) - cfg["origin"])
        )
        for key, w in states.items():
            scores[key].append(score(f, w).cpu().numpy())
    arr = {
        ("random_" if init == "random" else "") + key + "_query": np.concatenate(v)
        for key, v in scores.items()
    }
    assert all(np.isfinite(v).all() and len(v) == b - a for v in arr.values())
    np.savez_compressed(dst / "scores.npz", **arr)
    write(
        dst / "receipt.json",
        dict(
            task=task,
            seed=seed,
            init=init,
            input=cfg,
            parent=sha,
            variant="protected_target_response",
            weights={k: w.cpu().tolist() for k, w in states.items()},
            bank=digest(dst / "scores.npz"),
            seconds=time.monotonic() - started,
            prepare_seconds=trained - started,
        ),
    )
    print(task, seed, init, flush=True)


if __name__ == "__main__":
    j, n = map(int, sys.argv[1:3])
    tasks = sorted((ROOT / "inputs").iterdir())
    for task, seed in [(t.name, s) for t in tasks for s in SEEDS][j::n]:
        for init in ("source", "random"):
            run(task, seed, init)
