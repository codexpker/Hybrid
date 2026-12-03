"""Sealed public and isolated endpoint comparisons for the continuous state model."""

import json
import sys
import time
import numpy as np
import torch
from .operating_state import SEEDS, ARMS, parent, output_root
from .operating_adapt import (
    source_energy,
    extract,
    evaluate,
    calibration,
    train,
    score,
    check,
)
from .train import ROOT, digest, write


@torch.no_grad()
def normal_diagnostic(m, x, scale, weights):
    f = extract(m, x)
    features, d, v, p, _ = m.components(x)
    y = x[:, 64:].transpose(1, 2)
    mean_sd = (torch.linalg.inv(p).sum((-2, -1)).clamp_min(0) / 64).sqrt()
    z = torch.zeros(
        44 if getattr(m, "version", "").startswith("increment_") else 36,
        device=x.device,
    )
    rows = {}
    for mode, w in {"Z": z, **weights}.items():
        q, lv, alpha, g = evaluate(f, w, True)
        if not hasattr(m, "version"):
            centered_response = (v * alpha[..., None]).sum(-2) * g[..., None]
        else:
            mu, physical, lv, alpha, g = m.physical(x, w)
            centered_response = mu - lv[..., None] - d
            mean_sd = (
                torch.linalg.inv(physical).sum((-2, -1)).clamp_min(0) / 64
            ).sqrt()
        err = lv + centered_response.mean(-1) - y.mean(-1)
        rows[mode] = dict(
            windows=len(x),
            receivers=y.shape[1],
            predicted_level=float((lv + centered_response.mean(-1)).mean()),
            mean_observation=float(y.mean()),
            level_mae=float(err.abs().mean()),
            level_coverage=float((err.abs() <= 1.96 * mean_sd).float().mean()),
            nominal_halfwidth=float(1.96 * mean_sd.mean()),
            response_rms=float(centered_response.square().mean().sqrt()),
            lag_weight_change=float((alpha - evaluate(f, z, True)[2]).abs().mean()),
            system_median=float(score(q, scale).median()),
            system_p99=float(torch.quantile(score(q, scale), 0.99)),
            energy_p99=float(torch.quantile(q.flatten(), 0.99)),
        )
    return rows


def run(inp, arm, seed, init, normal_windows):
    ident = json.loads((inp / "identity.json").read_text())
    if init == "random" and not ident["eligible"]:
        return
    path = output_root(arm) / "banks" / inp.name / f"{arm}_{seed}_{init}"
    receipt = path / "receipt.json"
    m, sha = parent(arm, seed, init)
    if receipt.exists():
        j = json.loads(receipt.read_text())
        assert (
            j["parent"] == sha
            and j["input"] == ident
            and j["bank"] == digest(path / "scores.npz")
        )
        return
    tic = time.monotonic()
    scale = calibration(arm, seed, init)
    x = torch.from_numpy(np.load(inp / "numeric.npy")).cuda()
    offsets = torch.arange(-71, 1, device=x.device)

    def windows(ends):
        return x[
            torch.as_tensor(ends - ident["origin"], device=x.device)[:, None] + offsets
        ]

    weights = {}
    steps = {}
    if arm in (
        "adaptive",
        "response_adaptive",
        "coherent_full",
        "increment_full",
        "envelope_full",
    ):
        assert ident["plan"] == digest(inp / "plan.npz")
        plan = dict(np.load(inp / "plan.npz"))
        modes = (
            ["F"]
            if init == "random"
            else ["U", "replay", "ordinary32", "fixed_state"]
            + (["F", "normal_support"] if ident["eligible"] else [])
        )
        keys = (["u"] if init == "source" else []) + (
            ["copy", "positive", "negative"] if ident["eligible"] else []
        )
        ends = np.unique(np.concatenate([plan[k].ravel() for k in keys]))
        f = torch.cat(
            [extract(m, windows(ends[a : a + 128])) for a in range(0, len(ends), 128)]
        )
        for k in keys:
            plan[k] = np.searchsorted(ends, plan[k])
        for mode in modes:
            weights[mode] = train(f, plan, seed, init, mode, scale, arm)
            steps[mode] = len(
                plan[
                    "u"
                    if mode in ("U", "replay", "ordinary32", "fixed_state")
                    else "copy"
                ]
            )
        del f
    trained = time.monotonic()
    pp, qp = ident["panels"]["public"], ident["panels"]["query"]
    lo, hi = (
        qp
        if init == "random"
        else (min(pp[0], qp[0]), max(pp[1], qp[1]))
        if arm
        in (
            "adaptive",
            "response_adaptive",
            "coherent_full",
            "increment_full",
            "envelope_full",
        )
        else pp
    )
    scores = {}

    def add(k, values, a, b, span):
        i, j = max(span[0], a), min(span[1], b)
        if i < j:
            scores.setdefault(k, []).append(values[i - a : j - a].cpu().numpy())

    with torch.no_grad():
        for a in range(lo, hi, 256):
            b = min(a + 256, hi)
            x_batch = windows(np.arange(a, b))
            if arm == "response_adaptive" and init == "source":
                f, no_dc = extract(m, x_batch, with_dc=True)
                add("without_dc_public", score(no_dc, scale), a, b, pp)
            else:
                f = extract(m, x_batch)
            if init == "source":
                q = source_energy(f)
                zz = score(q, scale)
                add("Z_public", zz, a, b, pp)
                if arm in (
                    "adaptive",
                    "response_adaptive",
                    "coherent_full",
                    "increment_full",
                    "envelope_full",
                ):
                    add("Z_query", zz, a, b, qp)
                    # Same source weights; remove only the centered peer contribution in deployment.
                    q_off = source_energy(f, without_peer=True)
                    add(
                        "no_peer_response_public",
                        score(q_off.clamp_min(0), scale),
                        a,
                        b,
                        pp,
                    )
            if a < qp[1] and b > qp[0]:
                for name, w in weights.items():
                    add(
                        ("random_" if init == "random" else "") + name + "_query",
                        score(evaluate(f, w), scale),
                        a,
                        b,
                        qp,
                    )
    arr = {k: np.concatenate(v) for k, v in scores.items()}
    for k, v in arr.items():
        a, b = ident["panels"][k.rsplit("_", 1)[1]]
        assert len(v) == b - a and np.isfinite(v).all()
    diag = normal_diagnostic(m, normal_windows[inp.name], scale, weights)
    path.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path / "scores.npz", **arr)
    write(
        receipt,
        dict(
            task=inp.name,
            variant=arm,
            init=init,
            seed=seed,
            parent=sha,
            input=ident,
            scale=scale,
            bank=digest(path / "scores.npz"),
            seconds=time.monotonic() - tic,
            prepare_and_update_seconds=trained - tic,
            steps=steps,
            weights={k: w.tolist() for k, w in weights.items()},
            normal=diag,
        ),
    )
    print(inp.name, arm, seed, init, flush=True)


def main(shard, total, seeds=SEEDS, arms=ARMS):
    from .anchored_cross import normals

    normals_by_task = {
        name.split("-")[0] if name.startswith(("PSM", "SWAT")) else name: x
        for name, x in normals()
        if not name.startswith("source")
    }
    tasks = sorted((ROOT / "inputs").iterdir())
    for seed in seeds:
        for arm in arms:
            while not (
                output_root(arm) / "models" / f"{arm}_{seed}" / "receipt.json"
            ).exists():
                time.sleep(2)
            if arm in (
                "adaptive",
                "response_adaptive",
                "coherent_full",
                "increment_full",
                "envelope_full",
            ):
                for init in ("source", "random"):
                    write(
                        output_root(arm) / "checks" / f"{seed}_{init}_{shard}.json",
                        check(seed, init, arm),
                    )
            for inp in tasks[shard::total]:
                run(inp, arm, seed, "source", normals_by_task)
                if arm in (
                    "adaptive",
                    "response_adaptive",
                    "coherent_full",
                    "increment_full",
                    "envelope_full",
                ):
                    run(inp, arm, seed, "random", normals_by_task)


if __name__ == "__main__":
    main(
        *map(int, sys.argv[1:3]),
        seeds=(int(sys.argv[3]),) if len(sys.argv) > 3 else SEEDS,
        arms=(sys.argv[4],) if len(sys.argv) > 4 else ARMS,
    )
