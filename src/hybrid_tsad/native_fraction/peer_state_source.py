"""Matched training of history-to-level representations on normal TEP and HAI."""

import hashlib
import sys
import time
import numpy as np
import torch
from .joint_fit import cycles
from .joint_trajectory import SEEDS
from .normal_evidence import sufficient, score as old_score
from .protected_eval import parent
from .train import normal_groups, batches, digest, write
from .peer_state import OUT, ARMS, initial, features, score, predictors


def source(arm, seed):
    dst = OUT / "models" / f"{arm}_{seed}"
    if (dst / "receipt.json").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model, sha = parent("protected", seed, "source")
    groups = normal_groups("source")
    plan = hashlib.sha256()
    train = []
    for j, recs in enumerate(groups["fit"]):
        stream, seen, n = cycles(recs, np.random.default_rng(seed + 1009 * j))
        chunks = []
        for _ in range((max(n, 3072) + 31) // 32):
            ids = [next(stream) for _ in range(32)]
            plan.update(np.array(ids, dtype="<i8").tobytes())
            x = torch.tensor(
                np.stack([recs[k][a : a + 72] for k, a in ids]),
                device="cuda",
                dtype=torch.float32,
            )
            chunks.append(features(model, x))
        assert len(seen) == n
        train.append(torch.cat(chunks))
    valid = [
        features(model, x, True)
        for x in batches(groups["select"], np.random.default_rng(88201), 64)
    ]
    flat = initial(seed).requires_grad_()
    w = torch.zeros(10, device="cuda")
    ex = next(batches(groups["select"], np.random.default_rng(82719), 12))
    f, raw = features(model, ex, True)
    with torch.no_grad():
        torch.testing.assert_close(
            score(f, flat, w, arm),
            old_score(sufficient(model, ex), w[:3]),
            rtol=0,
            atol=0,
        )
        _, r, _, _ = predictors(f, raw, flat, w, arm)
        torch.testing.assert_close(r, raw[5], rtol=0, atol=0)
    torch.save(flat.detach(), dst / "initial.pt")
    opt = torch.optim.AdamW([flat], lr=0.002)
    rng = np.random.default_rng(seed + 33)
    best = float("inf")
    curve = []
    for step in range(961):
        if step % 80 == 0:
            with torch.no_grad():
                v = []
                level = []
                shape = []
                for bank, parts in valid:
                    _, r, _, s = predictors(bank, parts, flat, w, arm)
                    v.append(float(s.mean()))
                    level.append(float(r.mean(-1).square().mean()))
                    shape.append(float(r.var(-1, correction=0).mean()))
                fit = [float(score(t[:128], flat, w, arm).mean()) for t in train]
                curve.append(
                    dict(
                        step=step,
                        fit=fit,
                        select=v,
                        level_mse=level,
                        centered_mse=shape,
                    )
                )
                if np.mean(v) < best:
                    best = np.mean(v)
                    selected = step
                    torch.save(flat.detach(), dst / "selected.pt")
        if step == 960:
            break
        opt.zero_grad()
        loss = sum(
            score(t[rng.integers(len(t), size=16)], flat, w, arm).mean() / 2
            for t in train
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([flat], 3, error_if_nonfinite=True)
        opt.step()
    torch.save(flat.detach(), dst / "final.pt")
    write(
        dst / "receipt.json",
        dict(
            seed=seed,
            arm=arm,
            parent=sha,
            plan=plan.hexdigest(),
            selected=selected,
            curve=curve,
            params=len(flat),
            sha256=digest(dst / "selected.pt"),
            initial=digest(dst / "initial.pt"),
            seconds=time.monotonic() - start,
        ),
    )
    print(arm, seed, selected, flush=True)


if __name__ == "__main__":
    j, n = map(int, sys.argv[1:3])
    for arm, seed in [(a, s) for a in ARMS for s in SEEDS][j::n]:
        source(arm, seed)
