"""Source-only calibration and three-parameter adaptation on original, isolated plans."""

import numpy as np
import torch
from torch.nn import functional as F
from .normal_agreement_batch import endpoint, receiver
from .local_evidence_source import EDGE, source_data
from .timeradar_history_deviation_eval import position
from .normal_agreement import fit
from .normal_agreement_target import (
    OUT,
    OLD,
    source_model,
    model,
    mask_for,
    local_reconstruction,
    local_fields,
    read,
    dump,
    sha,
)


def weighted_stats(windows):
    # Normalization only; do not fit a conditional regressor for the initial arm.
    def average(fun):
        return np.mean(
            [
                np.mean(
                    [
                        np.mean(
                            [fun(x) for k, x in windows.items() if k[:2] == (d, r)], 0
                        )
                        for r in sorted({k[1] for k in windows if k[0] == d})
                    ],
                    0,
                )
                for d in (0, 1)
            ],
            0,
        )

    m = average(lambda x: x.mean((0, 1)))
    s = np.maximum(average(lambda x: ((x - m) ** 2).mean((0, 1))), 1e-8) ** 0.5
    return dict(mu=m.tolist(), sd=s.tolist(), beta=[0.0, 0.0], variance=1.0)


@torch.inference_mode()
def prepare(w, state):
    dest = w / OUT / state
    dest.mkdir(exist_ok=True, parents=True)
    groups = source_data(w)["fit"]
    net, parent = model(w, state)
    plan = read(w / OLD / "plan.json")["source"]
    raw_samples = {}
    samples = {}

    def sequence(g, r, t):
        return np.array(
            groups[g][r][t - (256 if g == 0 else 512) : t + 100], dtype=np.float32
        )

    for stage, role, g, r, t in plan:
        if stage != "fit":
            continue
        assert role == "fit"
        seq = torch.from_numpy(sequence(g, r, t))[None].cuda()
        copies = net(
            seq[:, :-100],
            seq[:, -100:],
            history_start=0,
            current_start=seq.shape[1] - 100,
        )[0][:, 0, -32:].double()
        fs, raw = local_fields(
            seq,
            copies.mean(0)[None],
            copies.var(0, correction=1)[None],
        )
        samples[g, r, t] = fs[0].cpu().numpy()
        raw_samples[g, r, t] = raw[0].cpu().numpy()
    cfg = source_model(w) if state == "full" else weighted_stats(samples)
    if state == "full":
        refit = fit(samples)
        for k in cfg:
            np.testing.assert_allclose(cfg[k], refit[k], rtol=1e-6, atol=1e-7)
        dump(dest / "raw.json", fit(raw_samples))
    dump(dest / "condition.json", cfg)
    with np.load(w / EDGE / "plans.npz") as p:
        replay = p["replay"][: (2000 if state == "full" else 240)]
    keys = np.unique(replay.reshape(-1, 3), axis=0)
    grams = np.empty((len(keys), 3, 3), dtype=np.float64)
    # Replay anchors the change in predicted conditional mean; it needs only T.
    for g in (0, 1):
        ids = np.flatnonzero(keys[:, 0] == g)
        for start in range(0, len(ids), 12):
            ii = ids[start : start + 12]
            seq = torch.from_numpy(
                np.stack([sequence(*row) for row in keys[ii]])
            ).cuda()
            mu, var = local_reconstruction(
                net, seq, mask_for(seq.shape[-1]), state == "initial"
            )
            x = seq[:, -32:].double()
            t = torch.stack(
                (((x - mu) / (var + 0.05**2).sqrt()).asinh(), var.log1p()), -1
            )
            t = (t - t.new_tensor(cfg["mu"][:2])) / t.new_tensor(cfg["sd"][:2])
            v = torch.cat((torch.ones_like(t[..., :1]), t), -1).flatten(1, 2)
            grams[ii] = (v.transpose(1, 2) @ v / v.shape[1]).cpu().numpy()
    np.savez(dest / "replay.npz", gram=grams, plan=position(keys, replay), keys=keys)
    dump(
        dest / "identity.json",
        dict(
            parent=parent,
            source_fit_windows=len(samples),
            replay_unique=len(keys),
            replay_plan=sha(w / EDGE / "plans.npz"),
            replay_bank=sha(dest / "replay.npz"),
            condition=sha(dest / "condition.json"),
        ),
    )
    print(state, len(keys), flush=True)


def adapt(g, keys, u, f, cfg, replay, plan, mode):
    parent = torch.tensor([0.0, *cfg["beta"]], dtype=torch.float64)
    theta = torch.nn.Parameter(parent.clone())
    opt = torch.optim.AdamW([theta], lr=0.003, weight_decay=0)
    n = 2000 if mode == "U" else 240
    ids = position(keys, u if mode == "U" else f["copy"])
    if mode == "F":
        pos, neg = [position(keys, f[k]) for k in ("positive", "negative")]
        weights = torch.as_tensor(f["weights"], dtype=torch.float64)
    curve = []
    for i in range(n):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 0.003 * min(1, (i + 1) / (n // 10))
        squared = receiver(g[ids[i]], theta, cfg["variance"])
        # Huber(sqrt(z), 0) = z/2 below z=1. Clamp only the inactive sqrt branch.
        robust = torch.where(
            squared <= 1, 0.5 * squared, squared.clamp_min(1).sqrt() - 0.5
        ).mean()
        delta = theta - parent
        preserve = delta @ replay[plan[i]].mean(0) @ delta / cfg["variance"]
        loss = robust + preserve
        if mode == "F":
            p = endpoint(g[pos[i]], theta, cfg["variance"])
            q = endpoint(g[neg[i]], theta, cfg["variance"])
            loss = loss + (F.softplus(1 + q - p) * weights).sum() / weights.sum()
        loss.backward()
        if not torch.isfinite(theta.grad).all():
            raise ValueError("Nonfinite conditional gradient")
        opt.step()
        if i == 0 or i + 1 == n or (i + 1) % 100 == 0:
            curve.append(
                [
                    i + 1,
                    float(loss.detach()),
                    float(robust.detach()),
                    float(preserve.detach()),
                ]
            )
    return dict(
        theta=theta.detach().tolist(), steps=n, curve=curve, source=parent.tolist()
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    torch.set_num_threads(1)
    prepare(Path.cwd(), sys.argv[1])
