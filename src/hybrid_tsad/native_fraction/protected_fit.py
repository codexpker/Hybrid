"""Matched, normal-only refitting of the inherited direction for the deployed structural residual."""

import hashlib
import sys
import time
import numpy as np
import torch
from .joint_fit import cycles
from .joint_trajectory import SEEDS
from .protected_trajectory import Protected, source_nll
from .trajectory_gap import OUT
from .revision_tail import groups
from .train import batches, digest, write


def fit(arm, seed):
    path = OUT / "models" / f"{arm}_{seed}"
    if (path / "receipt.json").exists():
        return
    tic = time.monotonic()
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = Protected(seed, "source", arm)
    data = groups("source")
    train = []
    valid = []
    fingerprint = hashlib.sha256()
    coverage = []

    def extract(x):
        return model.raw(x)[:3]

    with torch.no_grad():
        for i, records in enumerate(data["fit"]):
            stream, seen, n = cycles(records, np.random.default_rng(seed + 1009 * i))
            coverage.append(n)
            chunks = []
            for _ in range((max(3072, n) + 31) // 32):
                picks = [next(stream) for _ in range(32)]
                fingerprint.update(np.array(picks, dtype="<i8").tobytes())
                x = torch.tensor(
                    np.stack([records[j][a : a + 72] for j, a in picks]),
                    device="cuda",
                    dtype=torch.float32,
                )
                chunks.append(extract(x))
            assert len(seen) == n
            train.append(tuple(torch.cat(v) for v in zip(*chunks)))
        valid = [
            extract(x)
            for x in batches(data["select"], np.random.default_rng(88201), 64)
        ]
    opt = torch.optim.AdamW(model.noise.parameters(), lr=0.002)
    rng = np.random.default_rng(seed + 33)
    curve = []
    best = float("inf")
    for step in range(961):
        if step % 80 == 0:
            with torch.no_grad():
                losses = [float(source_nll(model.noise, *v).mean()) for v in valid]
                curve.append([step, *losses])
                if np.mean(losses) < best:
                    best = np.mean(losses)
                    selected = step
                    torch.save(model.noise.state_dict(), path / "selected.pt")
        if step == 960:
            break
        loss = 0
        for desc, q, ld in train:
            ix = rng.integers(len(q), size=16)
            loss = loss + source_nll(model.noise, desc[ix], q[ix], ld[ix]).mean() / len(
                train
            )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.noise.parameters(), 3, error_if_nonfinite=True
        )
        opt.step()
    write(
        path / "receipt.json",
        dict(
            arm=arm,
            seed=seed,
            selected=selected,
            curve=curve,
            steps=960,
            coverage=coverage,
            plan=fingerprint.hexdigest(),
            parent=model.parent_sha,
            sha256=digest(path / "selected.pt"),
            seconds=time.monotonic() - tic,
        ),
    )
    print(arm, seed, selected, flush=True)


if __name__ == "__main__":
    jobs = [(a, s) for a in ("protected", "rolling") for s in SEEDS]
    for a, s in jobs[int(sys.argv[1]) :: int(sys.argv[2])]:
        fit(a, s)
